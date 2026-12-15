"""ShopState - the only thing the six agents share.

Agents never call each other. The orchestrator decides what runs next, and
every piece of information passes through this object. That makes the state
shape the real interface of the system, which is why it is worth getting
right before seven node files depend on it.

----------------------------------------------------------------------------
Reducers, and the bug they prevent
----------------------------------------------------------------------------
LangGraph merges a node's return value into the state **by replacing** each
key it contains. For most fields that is what you want: a fresh Discovery run
should replace the previous candidates, not append to them.

For three fields it is quietly wrong:

``trace``
    Every node appends events. With replace semantics, each node wipes the
    trace and the panel shows only whatever the last agent did. Reduced with
    ``operator.add`` so updates concatenate.

``approvals``
    A dict keyed "gate1" and "gate2". Recording the Gate 2 approval would
    erase the Gate 1 one, which breaks the audit trail written into
    orders.json and the approval flag ``payment_sim.get_token`` checks.
    Reduced with ``operator.or_``, which merges dicts.

``messages``
    The conversation. Uses LangGraph's ``add_messages``, which also handles
    message ids and partial updates.

Everything else deliberately uses the default replace behaviour.

----------------------------------------------------------------------------
A node re-runs from the top when it resumes
----------------------------------------------------------------------------
After ``interrupt()`` returns, LangGraph re-executes the whole node, not just
the part after the interrupt. Anything before it happens **twice**.

With ``operator.add`` on ``trace`` that means duplicate rows - cosmetic. But
the same property applied to creating a purchase intent or adding cart lines
would mean two intents and a doubled cart, which is not cosmetic at all.

So: in the gate nodes, everything before ``interrupt()`` must be pure. The
rule is enforced by review and by tests/test_gates.py, not by this file -
but this is where it is written down.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from app.schemas import (
    Approval,
    Cart,
    CartLine,
    Comparison,
    Intent,
    MarketCheck,
    NearMiss,
    Order,
    OrderSummary,
    PolicyAnswer,
    PurchaseIntent,
    Recommendation,
    RelaxationNote,
    RetrievedPolicy,
    RetrievedProduct,
    Route,
    TraceEvent,
)


class ShopState(TypedDict, total=False):
    """Everything the graph knows about one conversation.

    ``total=False`` so nodes can return partial updates - which is how
    LangGraph nodes are meant to work. ``initial_state`` below populates the
    fields that must never be missing.
    """

    # --- conversation -----------------------------------------------------
    messages: Annotated[list[AnyMessage], add_messages]
    session_id: str

    # --- what the orchestrator decided ------------------------------------
    intent: Intent | None
    route: Route | None
    #: Products this turn is about: ids the shopper named ("is P-007
    #: breathable?") or positions resolved against the previous results
    #: ("the second one"). Resolved by the orchestrator node, never invented
    #: by the model.
    referenced_product_ids: list[str]

    # --- retrieval --------------------------------------------------------
    candidates: list[RetrievedProduct]
    retrieved_policies: list[RetrievedPolicy]
    #: Which soft constraint was dropped, if any. Must reach the final answer:
    #: silently widening a search and presenting the results as matches is a
    #: quiet form of lying.
    relaxation: RelaxationNote | None
    #: Products that failed exactly one constraint, so a dead end can still
    #: say something true.
    near_misses: list[NearMiss]
    #: True when the shopper asked about something this shop does not sell,
    #: as opposed to something it sells but cannot match. "We don't stock
    #: kayaks" and "nothing under £20 is waterproof" are different answers.
    off_catalogue: bool

    # --- agent outputs ----------------------------------------------------
    comparison: Comparison | None
    market_check: MarketCheck | None
    policy_answers: list[PolicyAnswer]
    #: The assembled, validated, cited answer. Set only after grounding.
    recommendation: Recommendation | None

    # --- cart and checkout ------------------------------------------------
    #: Lines the agent *wants* to add. Becomes `cart` only after Gate 1.
    proposed_cart: list[CartLine]
    cart: Cart
    purchase_intent: PurchaseIntent | None
    order_summary: OrderSummary | None
    order: Order | None

    # --- human decisions --------------------------------------------------
    #: "gate1" / "gate2" -> Approval. Merged, never replaced: Gate 2 must not
    #: erase the record of Gate 1.
    approvals: Annotated[dict[str, Approval], operator.or_]

    # --- observability ----------------------------------------------------
    #: Appended by every node. Concatenated, never replaced.
    trace: Annotated[list[TraceEvent], operator.add]
    #: Last error surfaced to the user, if any. Cleared at the start of a turn.
    error: str | None


def initial_state(session_id: str, message: str | None = None) -> ShopState:
    """A fresh state for a new conversation.

    Every collection is populated so nodes can append without checking for
    None first, and ``cart`` is a real empty Cart rather than None so the
    storefront and the agents always have something to read.
    """
    state: ShopState = {
        "messages": [],
        "session_id": session_id,
        "intent": None,
        "route": None,
        "referenced_product_ids": [],
        "candidates": [],
        "retrieved_policies": [],
        "relaxation": None,
        "near_misses": [],
        "off_catalogue": False,
        "comparison": None,
        "market_check": None,
        "policy_answers": [],
        "recommendation": None,
        "proposed_cart": [],
        "cart": Cart(session_id=session_id),
        "purchase_intent": None,
        "order_summary": None,
        "order": None,
        "approvals": {},
        "trace": [],
        "error": None,
    }
    if message is not None:
        from langchain_core.messages import HumanMessage

        state["messages"] = [HumanMessage(content=message)]
    return state


def turn_reset() -> dict[str, Any]:
    """Fields to clear at the start of each user turn.

    Retrieval results and the assembled answer belong to one turn. Carrying
    them forward lets a later answer cite products that were never retrieved
    for *this* question - which the grounding checker would then have to
    catch, having been handed a stale source set.

    Deliberately absent: ``cart``, ``purchase_intent``, ``approvals`` and
    ``trace``, all of which span the conversation.
    """
    return {
        "candidates": [],
        "retrieved_policies": [],
        "relaxation": None,
        "near_misses": [],
        "off_catalogue": False,
        "comparison": None,
        "market_check": None,
        "policy_answers": [],
        "recommendation": None,
        "proposed_cart": [],
        "error": None,
    }


# ---------------------------------------------------------------------------
# Trace helpers
# ---------------------------------------------------------------------------


def trace_start(agent: str, step: str, detail: str | None = None) -> TraceEvent:
    """Mark an agent as running. Returned inside a ``{"trace": [...]}`` update."""
    return TraceEvent(agent=agent, step=step, status="running", detail=detail)


def trace_done(
    agent: str,
    step: str,
    detail: str | None = None,
    duration_ms: int | None = None,
) -> TraceEvent:
    return TraceEvent(
        agent=agent, step=step, status="done", detail=detail, duration_ms=duration_ms
    )


def trace_tool(agent: str, tool: str, detail: str | None = None) -> TraceEvent:
    """A tool call, shown nested under its agent in the UI."""
    return TraceEvent(agent=agent, step="tool", status="done", tool=tool, detail=detail)


def trace_error(agent: str, step: str, detail: str) -> TraceEvent:
    return TraceEvent(agent=agent, step=step, status="error", detail=detail)
