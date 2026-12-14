"""The Comparison agent: rank the survivors, say what each one costs you.

Everything reaching this node already satisfies the shopper's hard
constraints - budget, features, stock. The question here is not *what is
allowed* but *what is best among what is allowed*, and what the shopper gives
up in return.

----------------------------------------------------------------------------
The one Sonnet structured call
----------------------------------------------------------------------------
Every other structured call in the project runs on Haiku. This one asks for
judgement about trade-offs, so it runs on the main tier - which makes it the
only call that exercises the ``json_schema`` path, since Sonnet 5.5 rejects
the forced ``tool_choice`` that ``function_calling`` depends on. If structured
output is going to break at the cutover, it breaks here first.

----------------------------------------------------------------------------
Failing proportionately
----------------------------------------------------------------------------
The comparison is optional: assemble produces a complete answer without one.
That shapes how bad output is handled.

* **Invented ids, or a price written out** - retry once, then drop the
  comparison entirely. A comparison citing a product the shopper cannot buy,
  or quoting a price that may be stale, is worse than no comparison.
* **A missing trade-off** - keep it, note it in the trace. The rule that
  every item needs a downside is what makes a comparison worth reading, but
  turning a stylistic lapse into a hard failure throws away something useful.
"""

from __future__ import annotations

import time

from pydantic import ValidationError

from app.graph.state import ShopState, trace_done, trace_start, trace_tool
from app.llm import structured
from app.prompts import load_prompt
from app.rag import grounding
from app.schemas import Comparison, Intent, MarketCheck
from app.services import catalog, price_tool

AGENT = "comparison"
CALL_SITE = "comparison"
MAX_TOKENS = 1200

#: How many candidates the model is shown. More than three so it has
#: something to choose between, few enough that the prompt stays small.
CANDIDATES_SHOWN = 5


# ===========================================================================
# Findings
# ===========================================================================


def _findings(state: ShopState, product_ids: list[str]) -> str:
    """What the model needs beyond the product documents.

    Market position is given for every candidate, not only the top pick, so
    the model can use it wherever it is relevant. Positions are stated in
    words; the figures stay out, per the prompt's no-prices rule.
    """
    lines: list[str] = []

    intent: Intent | None = state.get("intent")
    if intent is not None:
        asked = []
        if intent.must_have:
            asked.append(" and ".join(intent.must_have))
        if intent.item_type:
            asked.append(intent.item_type)
        if intent.season:
            asked.append(f"for {intent.season}")
        if intent.activity:
            asked.append(f"for {intent.activity}")
        if asked:
            lines.append(f"shopper_asked_for: {', '.join(asked)}")
        if intent.size:
            lines.append(f"size_wanted: {intent.size}")

    for product_id in product_ids:
        check = price_tool.check_market_price(product_id)
        if check is None:
            continue
        if check.position == "within":
            # Not worth a line in the prompt, per the prompt's own guidance.
            continue
        lines.append(
            f"market: {product_id} sits {check.position} a sample range "
            f"across {len(check.prices)} retailers ({check.label})"
        )

    if not lines:
        lines.append("no additional findings")
    return "<findings>\n" + "\n".join(lines) + "\n</findings>"


# ===========================================================================
# Validation
# ===========================================================================


def _check(comparison: Comparison, allowed: set[str]) -> tuple[list[str], list[str]]:
    """Separate the problems that must be fixed from those worth noting.

    Returns ``(hard, soft)``. Hard problems mean the comparison cannot be
    shown; soft ones mean it is worse than it should be.
    """
    hard: list[str] = []
    soft: list[str] = []

    for item in comparison.items:
        if item.product_id not in allowed:
            hard.append(
                f"[{item.product_id}] was not among the products you were given"
            )
        if not item.trade_offs:
            soft.append(f"{item.product_id} has no trade-off")

    ranks = [item.rank for item in comparison.items]
    if len(set(ranks)) != len(ranks):
        soft.append(f"duplicate ranks {ranks}")

    # Prices must not appear anywhere in a comparison - assemble renders them
    # from the catalogue, and a figure written here can be stale by the time
    # anyone reads it.
    text = " ".join(
        [comparison.summary]
        + [s for item in comparison.items for s in item.strengths]
        + [t for item in comparison.items for t in item.trade_offs]
    )
    for figure in grounding.LITERAL_PRICE.findall(text):
        hard.append(f"{figure!r} is a price; comparisons must not state prices")

    return hard, soft


# ===========================================================================
# The node
# ===========================================================================


def comparison_node(state: ShopState) -> dict:
    """Rank the candidates and attach the top pick's market check."""
    started = time.perf_counter()
    candidates = (state.get("candidates") or [])[:CANDIDATES_SHOWN]

    if not candidates:
        return {
            "comparison": None,
            "market_check": None,
            "trace": [trace_done(AGENT, "compare", "nothing to compare", 0)],
        }

    if len(candidates) == 1:
        # One survivor is not a comparison. Skip the model call entirely -
        # there is no trade-off to weigh against anything.
        only = candidates[0].product_id
        return {
            "comparison": None,
            "market_check": price_tool.check_market_price(only),
            "trace": [
                trace_done(AGENT, "compare", f"only {only} matched; nothing to rank", 0)
            ],
        }

    product_ids = [c.product_id for c in candidates]
    allowed = set(product_ids)
    system = load_prompt("comparison")
    base_human = (
        f"{grounding.format_sources(products=candidates)}\n\n"
        f"{_findings(state, product_ids)}"
    )

    trace = [
        trace_start(AGENT, "compare"),
        trace_tool(AGENT, "rank", f"{len(candidates)} candidates: {', '.join(product_ids)}"),
    ]

    runnable = structured(
        Comparison, tier="main", max_tokens=MAX_TOKENS, call_site=CALL_SITE
    )

    def attempt(correction: str | None) -> Comparison | None:
        human = base_human if correction is None else f"{base_human}\n\n{correction}"
        try:
            return runnable.invoke([("system", system), ("human", human)])
        except (ValidationError, Exception):
            return None

    comparison = attempt(None)
    hard, soft = _check(comparison, allowed) if comparison else (["no output"], [])

    if hard:
        correction = (
            "<correction>\nYour previous comparison had these problems:\n"
            + "\n".join(f"- {problem}" for problem in hard)
            + "\nUse only the product ids in <sources>, and never state a "
            "price.\n</correction>"
        )
        for problem in hard:
            trace.append(trace_tool(AGENT, "rejected", problem))
        comparison = attempt(correction)
        hard, soft = _check(comparison, allowed) if comparison else (["no output"], [])

    elapsed = int((time.perf_counter() - started) * 1000)

    if hard or comparison is None:
        # Optional feature, unusable output: drop it rather than show
        # something wrong. Assemble produces a complete answer without one.
        for problem in hard:
            trace.append(trace_tool(AGENT, "rejected", problem))
        trace.append(
            trace_done(AGENT, "compare", "comparison dropped; answer continues without it", elapsed)
        )
        return {
            "comparison": None,
            "market_check": price_tool.check_market_price(product_ids[0]),
            "trace": trace,
        }

    for problem in soft:
        trace.append(trace_tool(AGENT, "weak", problem))

    top = comparison.items[0].product_id if comparison.items else product_ids[0]
    market: MarketCheck | None = price_tool.check_market_price(top)

    ranked = " > ".join(item.product_id for item in comparison.items)
    detail = f"ranked {ranked}"
    if market is not None:
        detail += f"; {top} sits {market.position} the sample range"
    trace.append(trace_done(AGENT, "compare", detail, elapsed))

    return {"comparison": comparison, "market_check": market, "trace": trace}
