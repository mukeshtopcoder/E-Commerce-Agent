"""Assemble: the final answer the shopper reads.

Not a seventh agent. This is the orchestrator's last call - it merges what
the specialists produced into one cited reply and runs it past the grounding
checker before anyone sees it.

----------------------------------------------------------------------------
Two blocks go into the prompt
----------------------------------------------------------------------------
``<sources>``
    The retrieved product and policy documents, verbatim. Citations are
    validated against exactly this set, so anything not here cannot be
    mentioned by id.

``<findings>``
    What the other nodes worked out: the comparison, the policy answer, which
    constraint was relaxed, the near misses, the market range. Not citable,
    but it grounds figures - the shopper's own budget lives here, which is
    what lets the answer say "over the £100 you set" without that reading as
    an invented price.

**A product's own price never goes in findings.** It would be rejected as a
literal anyway (grounding.py treats catalogue prices as never-grounded), and
writing it there would be an attempt to talk the checker out of the rule that
exists to keep prices coming from products.json. Market comparisons pass the
range; the product price arrives as {{price:P-xxx}}.
"""

from __future__ import annotations

import time

from langchain_core.messages import AIMessage

from app.graph.state import ShopState, trace_done, trace_start, trace_tool
from app.llm import get_llm
from app.prompts import load_prompt
from app.rag import grounding
from app.schemas import Route, format_pence
from app.services import catalog
from app.services.catalog import ProductFilters

AGENT = "assemble"
CALL_SITE = "assemble"
MAX_TOKENS = 1500

#: Used when grounding cannot validate an answer after its retry.
ASSEMBLE_FALLBACK = (
    "I found some options but I'm not confident enough in how I was about to "
    "describe them. Could you tell me a bit more about what you need, and "
    "I'll try again?"
)


# ===========================================================================
# Findings
# ===========================================================================


def build_findings(state: ShopState) -> str:
    """Summarise what the other nodes established, for the prompt.

    Deliberately terse. Every line is tokens on the most expensive call in
    the graph, and the model needs facts rather than prose.
    """
    lines: list[str] = []
    route = state.get("route")
    lines.append(f"route: {route.value if route else 'unknown'}")

    intent = state.get("intent")
    if intent is not None and intent.max_price_pence is not None:
        # The shopper's own number. Present so the answer can refer back to
        # it; see the module docstring on why a product price is not.
        lines.append(f"shopper_budget: {format_pence(intent.max_price_pence)}")

    if error := state.get("error"):
        lines.append(f"clarification_needed: {error}")

    candidates = state.get("candidates") or []
    if candidates:
        listed = ", ".join(
            f"{c.product_id} ({catalog.get_product(c.product_id).name})"
            for c in candidates[:5]
            if catalog.product_exists(c.product_id)
        )
        lines.append(f"matches_in_rank_order: {listed}")

    comparison = state.get("comparison")
    if comparison is not None:
        for item in comparison.items:
            bits = []
            if item.strengths:
                bits.append("strengths " + "; ".join(item.strengths))
            if item.trade_offs:
                bits.append("trade-offs " + "; ".join(item.trade_offs))
            lines.append(f"compared_{item.rank}: {item.product_id} - {', '.join(bits)}")
        if comparison.summary:
            lines.append(f"comparison_summary: {comparison.summary}")

    for answer in state.get("policy_answers") or []:
        lines.append(f"policy_answer: {answer.answer}")

    relaxation = state.get("relaxation")
    if relaxation is not None and relaxation.dropped:
        lines.append(
            f"relaxed: {', '.join(relaxation.dropped)} - the budget was not changed"
        )

    for miss in (state.get("near_misses") or [])[:3]:
        lines.append(f"near_miss: {miss.product_id} - {miss.reason}")

    market = state.get("market_check")
    if market is not None and market.prices:
        lines.append(
            f"market_check: {market.product_id} sits {market.position} a sample "
            f"range of {format_pence(market.min_pence or 0)} to "
            f"{format_pence(market.max_pence or 0)} - {market.label}"
        )

    if state.get("off_catalogue"):
        # Different from "nothing matched your filters": we do not stock this
        # kind of thing at all, and saying so is the honest answer.
        lines.append("not_stocked: we do not sell anything of this kind")
    elif not candidates and route in (Route.FIND_AND_RECOMMEND, Route.REFINE):
        lines.append("no_products_matched: true")

    return "<findings>\n" + "\n".join(lines) + "\n</findings>"


def _effective_filters(state: ShopState) -> ProductFilters | None:
    """The constraints retrieval actually used, not the ones first asked for.

    When nothing matched, retrieval relaxes a soft constraint and says so.
    Checking the answer against the *original* intent then rejects the result
    it just legitimately produced: the shopper asked for a climbing jacket,
    retrieval widened to any activity and returned one, and grounding flagged
    it as violating "activity=climbing".

    The system did the right thing and then refused to say so - a failure that
    only appears on the relaxation path, which is exactly the path least
    likely to be exercised by hand.
    """
    route = state.get("route")
    if route in (Route.PRODUCT_QUESTION, Route.POLICY_QUESTION, Route.OUT_OF_SCOPE):
        # Nothing is being recommended, so there are no requirements to
        # violate. Applying them here is actively wrong: "is P-007
        # breathable?" parses "breathable" as a *required* feature, and
        # P-007 is not breathable - so answering the question honestly got
        # rejected as recommending an unsuitable product. They were asking,
        # not requiring.
        return None

    intent = state.get("intent")
    if intent is None:
        return None
    filters = ProductFilters.from_intent(intent)
    relaxation = state.get("relaxation")
    if relaxation is not None:
        for dropped in relaxation.dropped:
            try:
                filters = filters.relax(dropped)
            except ValueError:
                # Not a soft filter. Cannot happen via the retriever, but a
                # hand-built state should not take the whole turn down.
                continue
    return filters


# ===========================================================================
# The node
# ===========================================================================


def assemble_node(state: ShopState) -> dict:
    """Write, validate and record the final answer."""
    started = time.perf_counter()

    candidates = state.get("candidates") or []
    policies = state.get("retrieved_policies") or []
    filters = _effective_filters(state)

    findings = build_findings(state)
    sources = grounding.format_sources(products=candidates, policies=policies)

    system = load_prompt("assemble")
    base_human = f"{sources}\n\n{findings}"
    llm = get_llm("main", max_tokens=MAX_TOKENS, call_site=CALL_SITE)

    trace = [trace_start(AGENT, "write answer")]
    failure: Exception | None = None

    def generate(correction: str | None) -> str:
        nonlocal failure
        human = base_human if correction is None else f"{base_human}\n\n{correction}"
        try:
            reply = llm.invoke([("system", system), ("human", human)])
            return str(reply.content).strip()
        except Exception as exc:
            failure = exc
            return ""

    result = grounding.ground(
        generate,
        products=candidates,
        policies=policies,
        filters=filters,
        # Figures stated in findings - the shopper's budget, the market
        # range - are things the model was shown, so quoting them is reading
        # rather than inventing.
        context_texts=[findings],
        fallback=ASSEMBLE_FALLBACK,
    )

    elapsed = int((time.perf_counter() - started) * 1000)

    if failure is not None:
        trace.append(
            trace_done(
                AGENT, "write answer", f"model call failed: {type(failure).__name__}", elapsed
            )
        )
        recommendation = result.as_recommendation(state.get("relaxation"))
        return {
            "recommendation": recommendation,
            "messages": [AIMessage(content=recommendation.text)],
            "error": f"assemble: {type(failure).__name__}",
            "trace": trace,
        }

    for violation in result.violations:
        trace.append(trace_tool(AGENT, "grounding", str(violation)))

    if result.fallback_used:
        detail = "grounding failed twice; used the safe fallback"
    else:
        cited = ", ".join(result.product_ids + result.policy_ids) or "nothing"
        detail = f"cited {cited}"
        if result.attempts > 1:
            detail += f" (valid on attempt {result.attempts})"
    trace.append(trace_done(AGENT, "write answer", detail, elapsed))

    recommendation = result.as_recommendation(state.get("relaxation"))
    return {
        "recommendation": recommendation,
        # The answer joins the conversation, so the next turn's orchestrator
        # sees what was actually said rather than only what was retrieved.
        "messages": [AIMessage(content=recommendation.text)],
        "trace": trace,
    }
