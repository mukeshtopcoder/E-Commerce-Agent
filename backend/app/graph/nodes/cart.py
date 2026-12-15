"""Gate 1: the cart approval.

**Design rule 1 - humans decide, agents prepare.** This node proposes lines
and stops. Nothing reaches the cart, and no spending mandate exists, until
``interrupt()`` returns an explicit approval.

----------------------------------------------------------------------------
The node runs twice
----------------------------------------------------------------------------
When ``interrupt()`` resumes, LangGraph re-executes the node **from the
top**. Everything above the interrupt happens a second time.

That is survivable for reading state and building a proposal. It is not
survivable for side effects: creating the purchase intent above the
interrupt would create two mandates, and adding lines there would double the
cart. Both failures are silent - the shopper approves once and is charged
for two.

So the node has a strict shape:

    1. work out what to propose        pure, may run twice
    2. interrupt with that proposal    pauses here
    3. act on the decision             effects, runs once

Nothing in part 1 writes anything anywhere.

----------------------------------------------------------------------------
Three decisions, three behaviours
----------------------------------------------------------------------------
``approve``  lines are added - re-validated and re-priced from the catalogue,
             never trusted from the proposal - and a purchase intent is
             created for the resulting total.
``edit``     the shopper changed size, colour or quantity. The edits are
             applied through the same validation, and if they are impossible
             (a size that is out of stock) the gate opens again with the
             reason rather than failing the turn.
``reject``   nothing is added, any open mandate is cancelled, and the
             assistant asks what to change.
"""

from __future__ import annotations

import time
from typing import Any

from langgraph.types import interrupt

from app.graph.state import ShopState, trace_done, trace_start, trace_tool
from app.schemas import Approval, CartLine, Intent, format_pence
from app.services import cart_service, catalog, payment_sim

AGENT = "cart"
GATE = 1


# ===========================================================================
# Part 1: the proposal (pure - may run twice)
# ===========================================================================


def propose_lines(state: ShopState) -> list[CartLine]:
    """What we would add, if the shopper says yes.

    Reads state and the catalogue; writes nothing. Called again on resume,
    so it must produce the same answer twice and leave no trace of having
    been called.

    Size and colour are taken from the intent when stated. Where they are
    not, the first available option is proposed - the shopper sees it on the
    approval card and can change it there, which is the whole point of the
    card.
    """
    intent: Intent | None = state.get("intent")
    quantity = intent.quantity if intent else 1

    # What the shopper pointed at this turn, else the top recommendation.
    product_ids = [
        pid for pid in (state.get("referenced_product_ids") or [])
        if catalog.product_exists(pid)
    ]
    if not product_ids:
        candidates = state.get("candidates") or []
        product_ids = [c.product_id for c in candidates[:1]]

    lines: list[CartLine] = []
    for product_id in product_ids:
        if not catalog.product_exists(product_id):
            continue
        product = catalog.get_product(product_id)

        size = intent.size if intent and intent.size in product.sizes else None
        if size is None:
            size = next(
                (s for s in product.sizes if product.stock_for(s) > 0),
                product.sizes[0],
            )

        colour = None
        if intent is not None and intent.colour:
            colour = next(
                (c for c in product.colours if c.lower() == intent.colour.lower()),
                None,
            )
        colour = colour or product.colours[0]

        lines.append(
            CartLine(
                product_id=product_id,
                size=size,
                colour=colour,
                qty=quantity,
                unit_price_pence=product.price_pence,
                source="agent",
            )
        )
    return lines


def _payload(state: ShopState, lines: list[CartLine], problem: str | None = None) -> dict:
    """What the approval card shows.

    Deliberately complete: a shopper approving a purchase should see the
    item, the options, the unit price and the resulting total, not a
    summary that assumes they remember the conversation.
    """
    cart = state.get("cart")
    projected = cart_service.add_lines(cart, lines) if cart is not None else None
    return {
        "gate": GATE,
        "action": "approve_cart",
        "lines": [
            {
                "product_id": line.product_id,
                "name": catalog.get_product(line.product_id).name,
                "size": line.size,
                "colour": line.colour,
                "qty": line.qty,
                "unit_price": format_pence(line.unit_price_pence),
                "line_total": format_pence(line.line_total_pence),
                "sizes_available": [
                    s for s in catalog.get_product(line.product_id).sizes
                    if catalog.get_product(line.product_id).stock_for(s) > 0
                ],
                "colours_available": catalog.get_product(line.product_id).colours,
            }
            for line in lines
        ],
        "cart_total_after": format_pence(projected.total_pence) if projected else None,
        "problem": problem,
    }


# ===========================================================================
# Part 3: acting on the decision (effects - runs once)
# ===========================================================================


def _as_lines(raw: Any, fallback: list[CartLine]) -> list[CartLine]:
    """Turn an edited payload from the UI back into lines.

    Only size, colour and quantity are taken from it. Product and price come
    from the proposal and the catalogue, so an edited payload cannot
    introduce a different product or a different price.
    """
    if not isinstance(raw, list) or not raw:
        return fallback

    by_product = {line.product_id: line for line in fallback}
    out: list[CartLine] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        original = by_product.get(item.get("product_id"))
        if original is None:
            continue
        out.append(
            original.model_copy(
                update={
                    "size": item.get("size", original.size),
                    "colour": item.get("colour", original.colour),
                    "qty": int(item.get("qty", original.qty)),
                }
            )
        )
    return out or fallback


def cart_node(state: ShopState) -> dict:
    """Propose, pause, then act on what the shopper decided."""
    started = time.perf_counter()
    cart = state.get("cart")
    session_id = state.get("session_id") or "s_unknown"

    # ---- part 1: pure ----------------------------------------------------
    lines = propose_lines(state)
    if not lines:
        return {
            "proposed_cart": [],
            "trace": [
                trace_done(AGENT, "propose cart", "nothing to propose", 0)
            ],
        }

    # ---- part 2: pause ---------------------------------------------------
    # Everything above this line runs again on resume. Nothing above it
    # writes anything.
    decision = interrupt(_payload(state, lines))

    # ---- part 3: effects, once -------------------------------------------
    if not isinstance(decision, dict):
        decision = {"decision": str(decision)}
    choice = str(decision.get("decision", "reject")).strip().lower()

    trace = [
        trace_start(AGENT, "cart approval"),
        trace_tool(AGENT, "gate 1", f"shopper chose: {choice}"),
    ]
    elapsed = int((time.perf_counter() - started) * 1000)

    # Fail closed. Only an explicit approve or edit proceeds; anything else -
    # a typo, a malformed payload, a UI bug, a decision word we do not know -
    # is a refusal.
    #
    # This was the other way round once: reject was matched and everything
    # else fell through to the approve path, so "maybe later" bought a
    # jacket. An approval gate that fails open is not an approval gate.
    if choice not in ("approve", "edit"):
        if choice != "reject":
            trace.append(
                trace_tool(AGENT, "gate 1", f"unrecognised decision {choice!r}; treating as reject")
            )
        open_intent = payment_sim.open_intent_for(session_id)
        if open_intent is not None:
            payment_sim.cancel_intent(open_intent.intent_id, reason="rejected at gate 1")
        trace.append(trace_done(AGENT, "cart approval", "rejected; nothing added", elapsed))
        return {
            "proposed_cart": [],
            "approvals": {"gate1": Approval(gate=GATE, decision="reject")},
            "trace": trace,
        }

    wanted = _as_lines(decision.get("lines"), lines) if choice == "edit" else lines

    try:
        # Re-validated and re-priced from the catalogue. The proposal was
        # built before the shopper read it, and is not trusted about stock
        # or price now.
        updated = cart_service.add_lines(cart, wanted, source="agent")
    except cart_service.CartError as error:
        # The edit cannot be honoured. Open the gate again with the reason
        # rather than failing the turn - the shopper can pick another size.
        trace.append(trace_tool(AGENT, "rejected edit", error.message))
        retry = interrupt(_payload(state, lines, problem=error.message))
        retry_choice = str((retry or {}).get("decision", "reject")).lower()
        if retry_choice == "reject":
            trace.append(trace_done(AGENT, "cart approval", "rejected after edit", elapsed))
            return {
                "proposed_cart": [],
                "approvals": {"gate1": Approval(gate=GATE, decision="reject")},
                "trace": trace,
            }
        wanted = _as_lines(retry.get("lines"), lines)
        try:
            updated = cart_service.add_lines(cart, wanted, source="agent")
        except cart_service.CartError as second:
            trace.append(trace_done(AGENT, "cart approval", f"could not add: {second.message}", elapsed))
            return {
                "proposed_cart": [],
                "error": second.message,
                "approvals": {"gate1": Approval(gate=GATE, decision="reject")},
                "trace": trace,
            }

    # The mandate is created here, after approval, exactly once.
    intent = payment_sim.create_intent(session_id, updated)

    trace.append(trace_tool(AGENT, "purchase intent", payment_sim.describe(intent)))
    trace.append(
        trace_done(
            AGENT,
            "cart approval",
            f"{len(wanted)} line(s) added; cart total {format_pence(updated.total_pence)}",
            elapsed,
        )
    )
    return {
        "cart": updated,
        "proposed_cart": [],
        "purchase_intent": intent,
        "approvals": {
            "gate1": Approval(
                gate=GATE,
                decision="edit" if choice == "edit" else "approve",
                # Wrapped rather than stored bare: Approval.edits is a dict so
                # that a future gate can record more than line changes -
                # a delivery choice, a note - without changing the schema.
                edits={"lines": decision.get("lines")} if choice == "edit" else None,
            )
        },
        "trace": trace,
    }
