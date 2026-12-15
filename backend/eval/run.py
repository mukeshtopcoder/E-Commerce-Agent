"""Run the fixed test set against the graph, headless.

    python -m eval.run                 run everything
    python -m eval.run --group policy  one group
    python -m eval.run --case D01      one case
    python -m eval.run --quiet         summary only

    python -m eval.run --no-judge      skip the model judge

Built during Phase 3 rather than Phase 5 on purpose. Four of the plan's
metrics are pure code checks - routing, retrieval recall, constraint
satisfaction, gate compliance - so they can run against the stub today and
catch regressions for the rest of the build.

The three model-dependent metrics arrived at step 59:

  latency    measured all along; now reported as p50/p90/max rather than a
             bare median, because a demo is ruined by the slow tail, not by
             the middle.
  cost       read from the provider's own token report through the usage
             ledger in app/llm.py. On the stub the tokens are estimated from
             character counts and every figure says so - it exercises the
             arithmetic offline, it is not a bill.
  grounded   a Haiku judge, asked whether each sentence of an answer is
             supported by the sources that answer was given. It runs only
             against a real model: asking the stub to judge the stub would
             be two halves of the same fixture agreeing with each other.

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

from app.config import BACKEND_DIR, settings
from app.graph.build import build_graph, thread_config
from app.graph.state import initial_state
from app.rag import embeddings, index
from app.schemas import format_pence
from app.services import catalog, payment_sim
from pydantic import BaseModel, Field

from app import llm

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



# ===========================================================================
# The groundedness judge
# ===========================================================================


class Judgement(BaseModel):
    """What the judge is asked for. Deliberately narrow.

    A 1-5 "quality" score would measure the judge's taste. These three
    questions have a right answer that a careful reader could check, which is
    the only kind of judgement worth automating.
    """

    supported: bool = Field(
        description="Every factual claim in the answer is supported by the sources."
    )
    invented: list[str] = Field(
        default_factory=list,
        description="Claims in the answer that the sources do not support. Empty if none.",
    )
    cited_ids_all_supplied: bool = Field(
        description="Every id the answer cites appears among the sources."
    )
    reason: str = Field(description="One sentence, naming the worst problem or 'clean'.")


JUDGE_PROMPT = """You are checking one answer from a shopping assistant against \
the exact catalogue entries and policies it was given.

Your job is not to say whether the answer is helpful. It is to say whether \
every factual claim in it - prices, features, sizes, stock, policy terms - is \
supported by the sources below. An answer that is vague is fine. An answer \
that states a fact the sources do not contain is not, however plausible it is.

Treat a price as unsupported unless the exact figure appears in a source.
Treat a product or policy id as uncited if it is not in the sources.

<sources>
{sources}
</sources>

<answer>
{answer}
</answer>"""


def judge_answer(answer: str, source_texts: list[str]) -> dict[str, Any] | None:
    """Ask Haiku whether the answer is grounded in its sources.

    Returns None when there is nothing to judge, or when the judge itself
    fails - a broken judge must not be reported as a failed case. Its own
    cost is recorded under the ``eval_judge`` call site, so it never hides
    inside the agents' figures.
    """
    if not answer or not source_texts:
        return None
    try:
        verdict = llm.structured(
            Judgement, tier="fast", max_tokens=700, call_site="eval_judge"
        ).invoke(
            JUDGE_PROMPT.format(sources="\n\n".join(source_texts), answer=answer)
        )
    except Exception as exc:  # the judge is instrumentation, not a gate
        return {"error": f"{type(exc).__name__}: {exc}"}
    return verdict.model_dump()


def _source_texts(state: dict) -> list[str]:
    """The documents the answer was actually given, not the whole catalogue.

    Judging against everything in stock would pass an answer that cited a
    real product the agent never retrieved - which is precisely the failure
    the grounding checker exists to catch. Retrieval stores the document text
    it ranked, so this is the same string the prompt carried, character for
    character, rather than one rebuilt and hoped to match.
    """
    retrieved = [*(state.get("candidates") or []), *(state.get("retrieved_policies") or [])]
    return [item.source_text for item in retrieved if getattr(item, "source_text", "")]


def run_case(graph, case: dict, judge: bool = False) -> dict:
    """One case, start to finish, including any gate it opens."""
    case_id = case["id"]
    session = f"eval_{case_id}"
    config = thread_config(f"eval-{case_id}")
    payment_sim.reset()
    # Per case, so the cost figure is this case's and not the run's so far.
    llm.reset_usage()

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

    # Read before judging, so the judge's own tokens are not billed to the
    # agents it is judging.
    usage = llm.usage_report()
    answer = state.get("recommendation").text if state.get("recommendation") else None
    verdict = judge_answer(answer or "", _source_texts(state)) if judge else None

    return {
        "id": case_id,
        "group": case["group"],
        "query": case["query"],
        "passed": all(c["ok"] for c in checks),
        "checks": checks,
        "elapsed_ms": elapsed_ms,
        "usage": usage,
        "judge": verdict,
        "route": (state.get("route").value if state.get("route") else None),
        "products": _products(state),
        "policies": _policies(state),
        "answer": answer,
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

    # Latency as p50/p90/max, not a bare median. A demo is ruined by the slow
    # tail, and a median of 33ms hides a case that takes four seconds.
    times = sorted(r["elapsed_ms"] for r in results)
    def _at(fraction: float) -> int:
        if not times:
            return 0
        return times[min(len(times) - 1, int(len(times) * fraction))]

    usages = [r.get("usage") or {} for r in results]
    costs = [u.get("usd") for u in usages]
    return {
        "cases": len(results),
        "cases_passed": sum(r["passed"] for r in results),
        "stub_limited": len(flagged),
        "stub_limited_failing": sum(1 for r in flagged if not r["passed"]),
        "checks": len(all_checks),
        "checks_passed": sum(c["ok"] for c in all_checks),
        "by_group": by_group,
        "median_ms": _at(0.5),
        "p50_ms": _at(0.5),
        "p90_ms": _at(0.9),
        "max_ms": times[-1] if times else 0,
        "calls": sum(u.get("calls", 0) for u in usages),
        "input_tokens": sum(u.get("input_tokens", 0) for u in usages),
        "output_tokens": sum(u.get("output_tokens", 0) for u in usages),
        # None, not zero, if any case could not be priced - see llm.usage_report.
        "usd": None if any(c is None for c in costs) else sum(costs),
        "cost_estimated": any(u.get("estimated") for u in usages),
        "judged": sum(1 for r in results if r.get("judge")),
        "judged_grounded": sum(
            1 for r in results
            if (r.get("judge") or {}).get("supported")
            and (r.get("judge") or {}).get("cited_ids_all_supplied")
        ),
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
    parser.add_argument(
        "--judge",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="run the groundedness judge (default: on with a real provider, off on the stub)",
    )
    args = parser.parse_args(argv)

    # Judging the stub with the stub is two halves of one fixture agreeing
    # with each other, so it is off by default there - but it can be forced
    # on with --judge to check the plumbing.
    judge = settings.LLM_PROVIDER == "anthropic" if args.judge is None else args.judge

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
    # Building the first structured-output runnable costs about three
    # seconds. Without this it lands inside whichever case runs first and is
    # reported as that case's latency - the p90/max columns made it obvious
    # the moment they existed. main.py has always warmed it at startup; the
    # harness did not.
    llm.warm_llm()
    graph = build_graph()

    print(f"running {len(cases)} case(s)\n")
    results = []
    for case in cases:
        result = run_case(graph, case, judge=judge)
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
          f"   checks {summary['checks_passed']}/{summary['checks']}")
    print(f"  latency  p50 {summary['p50_ms']}ms   p90 {summary['p90_ms']}ms"
          f"   max {summary['max_ms']}ms")

    cost = summary["usd"]
    tokens = f"{summary['input_tokens']} in / {summary['output_tokens']} out"
    if cost is None:
        money = "unpriced (a model with no price in the table)"
    elif summary["cost_estimated"]:
        # Said in full every run. A figure this small is exactly the kind a
        # reader would quote in a slide without noticing it was a guess.
        money = f"~${cost:.4f} ESTIMATED from character counts, not a bill"
    else:
        money = f"${cost:.4f}"
    print(f"  spend    {summary['calls']} calls   {tokens} tokens   {money}")

    if judge:
        print(f"  grounded {summary['judged_grounded']}/{summary['judged']} judged")
        if settings.LLM_PROVIDER != "anthropic":
            # Without this line a reader sees "grounded 0/30" and concludes
            # the answers are ungrounded, when in fact nothing was judged.
            print("           ^ the stub is judging the stub: plumbing check "
                  "only, these verdicts mean nothing")
        for result in results:
            verdict = result.get("judge") or {}
            if verdict.get("error"):
                print(f"           {result['id']}: judge failed - {verdict['error']}")
            elif verdict and not (
                verdict.get("supported") and verdict.get("cited_ids_all_supplied")
            ):
                print(f"           {result['id']}: {verdict.get('reason')}")
                for claim in verdict.get("invented") or []:
                    print(f"             unsupported: {claim}")
    else:
        print("  grounded not judged (stub provider; pass --judge to force)")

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
