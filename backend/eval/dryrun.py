"""Three timed dry runs of the demo, through HTTP, as the browser drives it.

    python -m eval.dryrun                 three runs against 127.0.0.1:8000
    python -m eval.dryrun --runs 1        one run
    python -m eval.dryrun --base http://localhost:5173/api   through the Vite proxy

Step 62 of the build sequence, and the only one that is not a file: *demo day
fails on environment and nerves, not on code*. What this catches is the class
of failure a test suite cannot, because the suite calls the graph in-process:
a backend that is not running, a proxy that is not forwarding, a gate that
opens in a different order than the script expects, and a step that is slow
enough to look broken on a projector.

It drives the published API only. No imports from ``app`` - if this passes,
the demo works through the same door a browser uses.

Each step is timed and compared against a budget. The budgets are what a
viewer will tolerate, not what the code currently does: a step that takes
four seconds has already lost the room, whatever the median says.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from typing import Any

#: 127.0.0.1, not localhost, and the difference is two seconds a request.
#:
#: Python's resolver offers ::1 first for "localhost". Uvicorn binds IPv4
#: only, so the IPv6 connection sits there until it times out - about 2s on
#: Windows - and only then falls back. Every call paid it, uniformly, which is
#: what gave it away: a real slowdown is never that even. Measured:
#: 127.0.0.1 21ms, localhost 2060ms, against the same server in the same
#: second.
#:
#: Browsers and curl are unaffected - they race both families - and so is the
#: Vite proxy, which reaches the backend in 4ms. This is a trap for local
#: Python clients specifically, which is exactly what this harness is.
#:
#: The two servers bind opposite families, so the hostnames are not
#: interchangeable: uvicorn answers on 127.0.0.1 and refuses ::1, Vite answers
#: on ::1 and refuses 127.0.0.1. Hence --base http://localhost:5173/api for
#: the proxy - which is equally fast, because there the IPv6 attempt is the
#: one that succeeds.
DEFAULT_BASE = "http://127.0.0.1:8000/api"

#: Seconds. Deliberately generous - these are "the audience notices"
#: thresholds, not performance targets.
BUDGET_S = {
    "health": 2.0,
    "search": 6.0,
    "gate 1 opens": 6.0,
    "approve cart": 4.0,
    "ask to check out": 6.0,
    "gate 2 opens": 6.0,
    "confirm order": 6.0,
    "read the order back": 2.0,
}

GOAL = "I need a waterproof jacket under \u00a3100 for winter hiking"


class DryRunFailure(Exception):
    """The script did not reach the end. The message says where it stopped."""


def _call(base: str, path: str, payload: dict | None = None) -> Any:
    url = f"{base}{path}"
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST" if data else "GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:300]
        raise DryRunFailure(f"{path} returned {exc.code}: {detail}") from None
    except urllib.error.URLError as exc:
        raise DryRunFailure(
            f"could not reach {url} ({exc.reason}). Is the backend running?"
        ) from None


class Timer:
    """Records one step and says whether it stayed inside its budget."""

    def __init__(self) -> None:
        self.steps: list[tuple[str, float, bool]] = []

    def step(self, name: str, work) -> Any:
        started = time.perf_counter()
        result = work()
        elapsed = time.perf_counter() - started
        budget = BUDGET_S.get(name)
        within = budget is None or elapsed <= budget
        self.steps.append((name, elapsed, within))
        flag = "" if within else f"  OVER BUDGET ({budget:.1f}s)"
        print(f"    {name:22} {elapsed * 1000:>7.0f}ms{flag}")
        return result

    @property
    def total_s(self) -> float:
        return sum(elapsed for _, elapsed, _ in self.steps)

    @property
    def over_budget(self) -> list[str]:
        return [name for name, _, within in self.steps if not within]


def one_run(base: str, number: int) -> Timer:
    timer = Timer()
    print(f"  run {number}")

    health = timer.step("health", lambda: _call(base, "/health"))
    if not health.get("ready"):
        raise DryRunFailure("the server reports itself not ready")
    provider = (health.get("llm") or {}).get("provider")

    reply = timer.step("search", lambda: _call(base, "/chat", {"message": GOAL}))
    thread = reply["thread_id"]
    if not reply.get("answer"):
        raise DryRunFailure("the search turn produced no answer")
    if not reply.get("products"):
        raise DryRunFailure("the search turn found no products")
    if not reply.get("sources"):
        raise DryRunFailure("the answer cited nothing - grounding is not showing")

    # The recommendation proposes a cart, so gate 1 is already open here. The
    # script asserts it rather than assuming: an agent that silently skipped
    # the gate is the single worst thing that could happen in front of an
    # audience, and it would otherwise look like a smooth demo.
    gate = timer.step("gate 1 opens", lambda: reply.get("pending_gate"))
    if not gate or gate.get("gate") != 1:
        raise DryRunFailure(f"gate 1 did not open; pending_gate={gate}")
    if not gate.get("lines"):
        raise DryRunFailure("gate 1 opened with nothing to approve")

    approved = timer.step(
        "approve cart",
        lambda: _call(base, "/resume", {"thread_id": thread, "gate": 1, "decision": "approve"}),
    )
    if approved["cart"]["is_empty"]:
        raise DryRunFailure("the cart is still empty after approving gate 1")

    checkout = timer.step(
        "ask to check out",
        lambda: _call(base, "/chat", {"message": "check out", "thread_id": thread}),
    )
    gate2 = timer.step("gate 2 opens", lambda: checkout.get("pending_gate"))
    if not gate2 or gate2.get("gate") != 2:
        raise DryRunFailure(
            f"gate 2 did not open; route={checkout.get('route')} gate={gate2}"
        )
    if not gate2.get("can_confirm"):
        raise DryRunFailure(f"gate 2 refuses to confirm: {gate2.get('problems')}")
    if not gate2.get("simulated"):
        raise DryRunFailure("gate 2 does not say the payment is simulated")

    confirmed = timer.step(
        "confirm order",
        lambda: _call(base, "/resume", {"thread_id": thread, "gate": 2, "decision": "approve"}),
    )
    order_id = confirmed.get("order_id")
    if not order_id:
        raise DryRunFailure(f"no order was written: error={confirmed.get('error')}")

    order = timer.step("read the order back", lambda: _call(base, f"/orders/{order_id}"))
    if order["payment"]["status"] != "captured":
        raise DryRunFailure(f"payment status is {order['payment']['status']}")
    if not order["payment"]["simulated"]:
        raise DryRunFailure("the written order does not record the payment as simulated")
    if order["delivery"]["fee_display"] is None:
        raise DryRunFailure("the order came back without a delivery fee")

    print(f"    -> {order_id}  {order['total_display']}  "
          f"({order['delivery']['option']} {order['delivery']['fee_display']})"
          f"  provider={provider}")
    return timer


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--base", default=DEFAULT_BASE)
    args = parser.parse_args(argv)

    print(f"dry run against {args.base}\n")
    timers: list[Timer] = []
    for number in range(1, args.runs + 1):
        try:
            timers.append(one_run(args.base, number))
        except DryRunFailure as failure:
            print(f"\n  STOPPED in run {number}: {failure}")
            return 1
        print()

    print("=" * 60)
    totals = [t.total_s for t in timers]
    for number, total in enumerate(totals, 1):
        print(f"  run {number}  {total:.2f}s")
    if len(totals) > 1:
        print(f"  spread  {min(totals):.2f}s - {max(totals):.2f}s "
              f"(median {statistics.median(totals):.2f}s)")

    # The slowest observation of each step across every run, which is what a
    # viewer actually experiences - an average hides the one bad run.
    print("\n  slowest observation per step:")
    by_step: dict[str, float] = {}
    for timer in timers:
        for name, elapsed, _ in timer.steps:
            by_step[name] = max(by_step.get(name, 0.0), elapsed)
    for name, worst in by_step.items():
        budget = BUDGET_S.get(name)
        flag = "  OVER" if budget and worst > budget else ""
        print(f"    {name:22} {worst * 1000:>7.0f}ms{flag}")

    over = sorted({name for t in timers for name in t.over_budget})
    print("=" * 60)

    # Every clean run buys a unit, and stock is held in memory (OQ-10). Three
    # rehearsals took the demo jacket from four sizes to two; enough of them
    # and the headline product is out of stock when it matters. Restarting
    # the backend resets it, because nothing is written back to products.json
    # - the one time that limitation is convenient.
    if timers:
        print(f"  {len(timers)} run(s) each bought a unit. Stock is in memory:"
              "\n  restart the backend before the real demo to reset it.")

    if over:
        print(f"  {len(over)} step(s) over budget: {', '.join(over)}")
        return 1
    print(f"  {len(timers)} clean run(s). Every step inside budget.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
