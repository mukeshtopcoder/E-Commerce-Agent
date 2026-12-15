"""Gate 2: the order approval, and the only place money is ever spent.

Same shape as Gate 1 - propose, pause, act - and the same hazard: the node
re-executes from the top when ``interrupt()`` resumes, so everything above
the pause must be pure. Here that matters more than it did at the cart,
because the effects below the pause are a payment and an order record.

----------------------------------------------------------------------------
Why the approval is passed to get_token rather than checked here
----------------------------------------------------------------------------
This node could simply not call ``process`` when the shopper rejects. It
does that too. But the real guarantee is one level down: ``get_token``
refuses unless an Approval for gate 2 exists in graph state, which it is
handed explicitly.

So a bug in this node - a mis-read decision, an edge wired wrong, a future
refactor that loses the check - still cannot produce a payment. The gate is
the user interface; the token is the lock.

----------------------------------------------------------------------------
Three decisions
----------------------------------------------------------------------------
``approve``  token retrieved, payment processed, stock taken, order written.
``edit``     back to the cart. Nothing is charged; the mandate stays open so
             the shopper can change something and return.
``reject``   the mandate is cancelled and the cart is kept, because wanting
             to think about it is not the same as wanting to start again.
"""

from __future__ import annotations

import time

from langgraph.types import interrupt

from app.graph.state import ShopState, trace_done, trace_start, trace_tool
from app.schemas import Approval, OrderSummary, format_pence
from app.services import cart_service, catalog, orders, payment_sim

AGENT = "checkout"
GATE = 2


# ===========================================================================
# Part 1: the summary (pure - may run twice)
# ===========================================================================


def build_summary(state: ShopState) -> OrderSummary | None:
    """What the shopper is being asked to pay for.

    Reads and computes; writes nothing. Prices are re-read from the
    catalogue first, because this is the last moment before money and the
    cart may have been sitting in a browser tab for a while.
    """
    cart = state.get("cart")
    if cart is None or cart.is_empty:
        return None

    fresh = cart_service.recompute(cart)
    intent = state.get("purchase_intent")

    policy_ids = []
    for answer in state.get("policy_answers") or []:
        policy_ids.extend(answer.policy_ids)
    seen: set[str] = set()
    policy_ids = [p for p in policy_ids if not (p in seen or seen.add(p))]

    within = True
    if intent is not None:
        within = not payment_sim.check_within_limit(intent, fresh)

    return OrderSummary(
        lines=list(fresh.lines),
        delivery=fresh.delivery,
        subtotal_pence=fresh.subtotal_pence,
        total_pence=fresh.total_pence,
        policy_ids=policy_ids,
        within_intent_limit=within,
    )


def _payload(state: ShopState, summary: OrderSummary) -> dict:
    """The checkout card. Everything needed to decide, nothing more.

    The card is shown, not the card number: ``masked`` is the only form of
    the payment method that exists outside the payment module.
    """
    card = payment_sim.get_card()
    intent = state.get("purchase_intent")
    problems = (
        payment_sim.check_within_limit(intent, state["cart"]) if intent else
        ["No approval is recorded for this cart."]
    )
    return {
        "gate": GATE,
        "action": "confirm_order",
        "lines": [
            {
                "product_id": line.product_id,
                "name": catalog.get_product(line.product_id).name,
                "size": line.size,
                "colour": line.colour,
                "qty": line.qty,
                "line_total": format_pence(line.line_total_pence),
            }
            for line in summary.lines
        ],
        "delivery": {
            "option": summary.delivery.option,
            "fee": format_pence(summary.delivery.fee_pence),
            "eta": summary.delivery.eta_days,
        },
        "subtotal": format_pence(summary.subtotal_pence),
        "total": format_pence(summary.total_pence),
        "policies": summary.policy_ids,
        "payment_method": card.masked,
        "simulated": True,
        "can_confirm": not problems,
        "problems": problems,
    }


# ===========================================================================
# The node
# ===========================================================================


def checkout_node(state: ShopState) -> dict:
    """Summarise, pause, then pay - or not."""
    started = time.perf_counter()
    session_id = state.get("session_id") or "s_unknown"

    # ---- part 1: pure ----------------------------------------------------
    summary = build_summary(state)
    if summary is None:
        return {
            "order_summary": None,
            "trace": [trace_done(AGENT, "checkout", "the cart is empty", 0)],
        }

    intent = state.get("purchase_intent")
    if intent is None:
        # Reaching checkout without an approved cart means Gate 1 never
        # happened. Refuse rather than inventing a mandate here.
        return {
            "order_summary": summary,
            "error": "This cart has not been approved yet.",
            "trace": [
                trace_done(AGENT, "checkout", "no purchase intent; gate 1 not passed", 0)
            ],
        }

    # ---- part 2: pause ---------------------------------------------------
    decision = interrupt(_payload(state, summary))

    # ---- part 3: effects, once -------------------------------------------
    if not isinstance(decision, dict):
        decision = {"decision": str(decision)}
    choice = str(decision.get("decision", "reject")).strip().lower()

    trace = [
        trace_start(AGENT, "order approval"),
        trace_tool(AGENT, "gate 2", f"shopper chose: {choice}"),
    ]
    elapsed = int((time.perf_counter() - started) * 1000)

    # Fail closed, as at Gate 1. Only an explicit approve spends money.
    if choice == "edit":
        trace.append(
            trace_done(AGENT, "order approval", "back to the cart; nothing charged", elapsed)
        )
        return {
            "order_summary": summary,
            "approvals": {"gate2": Approval(gate=GATE, decision="edit")},
            "trace": trace,
        }

    if choice != "approve":
        if choice != "reject":
            trace.append(
                trace_tool(AGENT, "gate 2", f"unrecognised decision {choice!r}; treating as reject")
            )
        payment_sim.cancel_intent(intent.intent_id, reason="rejected at gate 2")
        trace.append(
            trace_done(AGENT, "order approval", "cancelled; the cart is kept", elapsed)
        )
        return {
            "order_summary": summary,
            "purchase_intent": None,
            "approvals": {"gate2": Approval(gate=GATE, decision="reject")},
            "trace": trace,
        }

    # ---- approved --------------------------------------------------------
    approvals = {**(state.get("approvals") or {}),
                 "gate2": Approval(gate=GATE, decision="approve")}
    cart = cart_service.recompute(state["cart"])

    try:
        # The lock. Refuses without the approval it is handed.
        token = payment_sim.get_token(intent.intent_id, approvals)
    except payment_sim.PaymentError as error:
        trace.append(trace_done(AGENT, "order approval", f"blocked: {error.message}", elapsed))
        return {
            "order_summary": summary,
            "error": error.message,
            "approvals": {"gate2": Approval(gate=GATE, decision="approve")},
            "trace": trace,
        }

    payment = payment_sim.process(intent.intent_id, cart, token)
    trace.append(trace_tool(AGENT, "payment", f"{payment.status}: {payment.message}"))

    if payment.status != "captured":
        # Not an error - a decline is an outcome. The mandate stays open so
        # the shopper can fix the problem and try again.
        trace.append(
            trace_done(AGENT, "order approval", f"payment {payment.status}", elapsed)
        )
        return {
            "order_summary": summary,
            "error": payment.message,
            "approvals": {"gate2": Approval(gate=GATE, decision="approve")},
            "trace": trace,
        }

    payment_sim.confirm(intent.intent_id, cart, payment)
    order = orders.save_order(
        session_id=session_id,
        cart=cart,
        payment=payment,
        approvals=approvals,
        policies_shown=summary.policy_ids,
    )

    trace.append(trace_tool(AGENT, "order", orders.describe(order)))
    trace.append(
        trace_done(
            AGENT, "order approval",
            f"{order.order_id} placed for {format_pence(order.total_pence)}",
            elapsed,
        )
    )
    return {
        "order": order,
        "order_summary": summary,
        # The cart is emptied because it has been bought. The mandate is
        # closed, so it is cleared too.
        "cart": cart_service.clear(cart),
        "purchase_intent": None,
        "approvals": {"gate2": Approval(gate=GATE, decision="approve")},
        "trace": trace,
    }
