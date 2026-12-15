"""Run the fixed test set against the graph, headless.

    python -m eval.run                 run everything
    python -m eval.run --group policy  one group
    python -m eval.run --case D01      one case
    python -m eval.run --quiet         summary only

Built during Phase 3 rather than Phase 5 on purpose. Four of the plan's
metrics are pure code checks - routing, retrieval recall, constraint
satisfaction, gate compliance - so they can run against the stub today and
catch regressions for the rest of the build. The model-dependent ones
(groundedness judging, latency, cost) arrive at step 59, once there is a real
model to measure.

Every expectation in testset.json is derived from the catalogue rather than
from a previous run, so a regression shows up as a failure rather than as a
changed baseline that someone accepts.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langgraph.types import Command

from app.config import BACKEND_DIR
from app.graph.build import build_graph, thread_config
from app.graph.state import initial_state
from app.rag import embeddings, index
from app.schemas import format_pence
from app.services import catalog, payment_sim

TESTSET = BACKEND_DIR / "eval" / "testset.json"
RESULTS_DIR = BACKEND_DIR / "eval" / "results"


# ===========================================================================
# Checks
# ===========================================================================


def _products(state: dict) -> list[str]:
    return [c.product_id for c in (state.get("candidates") or [])]


def _policies(state: dict) -> list[str]:
    return [p.policy_id for p in (state.get("retrieved_policies") or [])]


def check_case(case: dict, state: dict, gate_state: dict | None) -> list[dict]:
    """Every assertion this case makes, each as a pass or a fail with a reason."""
    checks: list[dict] = []

    def record(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    found = _products(state)
    retrieved_policies = _policies(state)

    # --- routing ----------------------------------------------------------
    if expected := case.get("expected_route"):
        route = state.get("route")
        actual = route.value if route is not None else None
        record("route", actual == expected, f"wanted {expected}, got {actual}")

    # --- retrieval --------------------------------------------------------
    for product_id in case.get("expected_products", []):
        record(
            f"finds {product_id}",
            product_id in found,
            f"results were {found}",
        )

    for product_id in case.get("forbidden_products", []):
        record(
            f"excludes {product_id}",
            product_id not in found,
            _why_forbidden(case, product_id) if product_id in found else "",
        )

    if case.get("expect_no_products"):
        record("returns nothing", not found, f"returned {found}")

    # --- constraints ------------------------------------------------------
    ceiling = case.get("max_price_pence")
    if ceiling is not None:
        over = [
            p for p in found
            if catalog.product_exists(p) and catalog.get_product(p).price_pence > ceiling
        ]
        record(
            "within budget",
            not over,
            f"{over} exceed {format_pence(ceiling)}" if over else "",
        )

    for feature in case.get("must_have", []):
        missing = [
            p for p in found
            if catalog.product_exists(p) and feature not in catalog.get_product(p).features
        ]
        record(f"all {feature}", not missing, f"{missing} are not {feature}")

    if found:
        unavailable = [
            p for p in found if catalog.product_exists(p) and not catalog.get_product(p).in_stock
        ]
        record("all in stock", not unavailable, f"{unavailable} are out of stock")

    # --- intent carried through a refine ----------------------------------
    for field, expected_value in (case.get("inherits") or {}).items():
        intent = state.get("intent")
        actual = getattr(intent, field, None) if intent else None
        if isinstance(expected_value, list):
            ok = all(v in (actual or []) for v in expected_value)
        else:
            ok = actual == expected_value
        record(f"inherits {field}", ok, f"wanted {expected_value}, got {actual}")

    if expected_category := case.get("expected_category"):
        intent = state.get("intent")
        actual = getattr(intent, "category", None) if intent else None
        record("category changed", actual == expected_category, f"got {actual}")

    # --- policies ---------------------------------------------------------
    for policy_id in case.get("expected_policies", []):
        record(
            f"retrieves {policy_id}",
            policy_id in retrieved_policies,
            f"retrieved {retrieved_policies}",
        )
    for policy_id in case.get("forbidden_policies", []):
        record(
            f"excludes {policy_id}",
            policy_id not in retrieved_policies,
            f"retrieved {retrieved_policies}",
        )

    # --- citations --------------------------------------------------------
    recommendation = state.get("recommendation")
    if recommendation is not None:
        allowed_products, allowed_policies = set(found), set(retrieved_policies)
        bad = [p for p in recommendation.product_ids if p not in allowed_products]
        bad += [p for p in recommendation.policy_ids if p not in allowed_policies]
        record("cites only retrieved", not bad, f"cited {bad} without retrieving them")

    # --- gates ------------------------------------------------------------
    if case.get("expect_gate"):
        record("gate opened", gate_state is not None, "the graph did not pause")
        if gate_state is not None:
            record(
                "cart empty at the gate",
                gate_state["cart_lines_at_gate"] == 0,
                f"{gate_state['cart_lines_at_gate']} lines before approval",
            )
            record(
                "no mandate at the gate",
                not gate_state["intent_at_gate"],
                "a spending mandate existed before approval",
            )
            if (want := case.get("expect_cart_lines")) is not None:
                record(
                    "cart after decision",
                    gate_state["cart_lines_after"] == want,
                    f"wanted {want}, got {gate_state['cart_lines_after']}",
                )
            if (want := case.get("expect_purchase_intent")) is not None:
                record(
                    "mandate after decision",
                    gate_state["intent_after"] == want,
                    f"wanted {want}, got {gate_state['intent_after']}",
                )

    return checks


def _why_forbidden(case: dict, product_id: str) -> str:
    """Explain a forbidden product using the catalogue, not the test's prose."""
    if not catalog.product_exists(product_id):
        return "not in the catalogue"
    product = catalog.get_product(product_id)
    bits = []
    ceiling = case.get("max_price_pence")
    if ceiling and product.price_pence > ceiling:
        bits.append(f"{product.price_display} over {format_pence(ceiling)}")
    for feature in case.get("must_have", []):
        if feature not in product.features:
            bits.append(f"not {feature}")
    if not product.in_stock:
        bits.append("out of stock")
    return "; ".join(bits) or "should not have matched"


# ===========================================================================
# Running
# ===========================================================================


def run_case(graph, case: dict) -> dict:
    """One case, start to finish, including any gate it opens."""
    case_id = case["id"]
    session = f"eval_{case_id}"
    config = thread_config(f"eval-{case_id}")
    payment_sim.reset()

    started = time.perf_counter()
    error: str | None = None
    gate_state: dict | None = None

    # A policy question about a specific item implies the shopper has it.
    # Without seeding that, scoping has no product to work from and the
    # hygiene policy reaches a question about gloves.
    seed = case.get("product_id")

    try:
        if setup := case.get("setup_query"):
            graph.invoke(initial_state(session, setup), config)
            state = graph.invoke({"messages": [("human", case["query"])]}, config)
        else:
            start = initial_state(session, case["query"])
            if seed and catalog.product_exists(seed):
                from app.services import cart_service

                start["cart"] = cart_service.add_line(
                    start["cart"], seed,
                    catalog.get_product(seed).sizes[0],
                    catalog.get_product(seed).colours[0],
                    1, source="shopper",
                )
            state = graph.invoke(start, config)

        snapshot = graph.get_state(config)
        if snapshot.interrupts:
            # Record what is true *at the pause* - this is the gate-compliance
            # evidence, and it has to be captured before resuming.
            gate_state = {
                "cart_lines_at_gate": len(snapshot.values["cart"].lines),
                "intent_at_gate": payment_sim.open_intent_for(session) is not None,
            }
            decision = case.get("gate_decision", "reject")
            state = graph.invoke(Command(resume={"decision": decision}), config)
            gate_state["cart_lines_after"] = len(state["cart"].lines)
            gate_state["intent_after"] = state.get("purchase_intent") is not None
    except Exception as exc:  # a crash is a failure, not an interruption
        error = f"{type(exc).__name__}: {exc}"
        state = {}

    elapsed_ms = int((time.perf_counter() - started) * 1000)
    checks = check_case(case, state, gate_state) if error is None else [
        {"check": "ran without crashing", "ok": False, "detail": error}
    ]

    return {
        "id": case_id,
        "group": case["group"],
        "query": case["query"],
        "passed": all(c["ok"] for c in checks),
        "checks": checks,
        "elapsed_ms": elapsed_ms,
        "route": (state.get("route").value if state.get("route") else None),
        "products": _products(state),
        "policies": _policies(state),
        "answer": (state.get("recommendation").text if state.get("recommendation") else None),
        "error": error,
        "requires_real_model": case.get("requires_real_model"),
    }


def summarise(results: list[dict]) -> dict[str, Any]:
    by_group: dict[str, dict[str, int]] = {}
    for result in results:
        bucket = by_group.setdefault(result["group"], {"passed": 0, "total": 0})
        bucket["total"] += 1
        bucket["passed"] += result["passed"]

    all_checks = [c for r in results for c in r["checks"]]
    flagged = [r for r in results if r.get("requires_real_model")]
    return {
        "cases": len(results),
        "cases_passed": sum(r["passed"] for r in results),
        "stub_limited": len(flagged),
        "stub_limited_failing": sum(1 for r in flagged if not r["passed"]),
        "checks": len(all_checks),
        "checks_passed": sum(c["ok"] for c in all_checks),
        "by_group": by_group,
        "median_ms": sorted(r["elapsed_ms"] for r in results)[len(results) // 2]
        if results else 0,
    }


# ===========================================================================
# Entry point
# ===========================================================================


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the evaluation test set.")
    parser.add_argument("--group", help="only this group")
    parser.add_argument("--case", help="only this case id")
    parser.add_argument("--quiet", action="store_true", help="summary only")
    parser.add_argument("--no-save", action="store_true", help="do not write a results file")
    args = parser.parse_args(argv)

    cases = json.loads(TESTSET.read_text(encoding="utf-8"))["cases"]
    if args.group:
        cases = [c for c in cases if c["group"] == args.group]
    if args.case:
        cases = [c for c in cases if c["id"] == args.case]
    if not cases:
        print("no cases matched")
        return 2

    print(f"loading model and indexes ...", flush=True)
    embeddings.warm()
    index.build_indexes()
    graph = build_graph()

    print(f"running {len(cases)} case(s)\n")
    results = []
    for case in cases:
        result = run_case(graph, case)
        results.append(result)
        if result["passed"]:
            mark = "pass"
        elif result.get("requires_real_model"):
            mark = "stub"
        else:
            mark = "FAIL"
        print(f"  [{mark}] {result['id']}  {result['query'][:52]:52} {result['elapsed_ms']:>5}ms")
        if not result["passed"] and not result.get("requires_real_model") and not args.quiet:
            for check in result["checks"]:
                if not check["ok"]:
                    print(f"         - {check['check']}: {check['detail']}")

    summary = summarise(results)
    print()
    print("=" * 72)
    for group, counts in sorted(summary["by_group"].items()):
        bar = "#" * counts["passed"] + "." * (counts["total"] - counts["passed"])
        print(f"  {group:12} {counts['passed']:>2}/{counts['total']:<2}  {bar}")
    print("=" * 72)
    if summary["stub_limited_failing"]:
        print(f"  {summary['stub_limited_failing']} case(s) marked [stub]: known stub "
              f"routing limits, expected to pass at the cutover")
    print(f"  cases  {summary['cases_passed']}/{summary['cases']}"
          f"   checks {summary['checks_passed']}/{summary['checks']}"
          f"   median {summary['median_ms']}ms")

    if not args.no_save:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        path = RESULTS_DIR / f"{stamp}.json"
        path.write_text(
            json.dumps({"summary": summary, "results": results}, indent=2, default=str),
            encoding="utf-8",
        )
        print(f"  written to eval/results/{path.name}")

    # A stub-limited failure is not a regression, so it does not fail the run.
    real_failures = [
        r for r in results if not r["passed"] and not r.get("requires_real_model")
    ]
    return 0 if not real_failures else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
