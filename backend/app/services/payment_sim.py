"""Simulated payment, shaped like Visa Intelligent Commerce.

**Design rule 5: no real money, no real card data.** No code path here
touches a card number, because ``EnrolledCard`` has no field to hold one.
The agent sees a token reference; the shopper sees a brand and four digits.

----------------------------------------------------------------------------
The full interface, and what exists yet
----------------------------------------------------------------------------
The module is shaped so a real Visa sandbox could replace it without any
agent changing:

    enroll          create a tokenised card              implemented
    create_intent   a spending mandate, after Gate 1     implemented
    update_intent   the cart changed                     implemented
    cancel_intent   the shopper said no                  implemented
    get_token       retrieve credentials, after Gate 2   implemented
    process         run the mock payment                 implemented
    confirm         close the mandate, take the stock    implemented

``get_token`` is the narrowest point in the system. Everything upstream can
be wrong or bypassed and a payment still cannot happen without an Approval
object for gate 2 in graph state. That state is passed in rather than read
from a global, so a caller cannot satisfy the check by arranging for the
right thing to be true somewhere else.

----------------------------------------------------------------------------
What max_amount is, and why
----------------------------------------------------------------------------
The design says the ceiling is "the user's budget times quantity", which
only works when the cart holds one kind of thing. This implementation uses
**the approved cart total**, delivery included - the number the shopper
actually looked at when they clicked approve (open question OQ-9).

There is no headroom. If the total later rises - a quantity raised at a Gate
1 edit, a switch to express delivery - the payment is refused and the
shopper is asked to approve the new amount, which creates a new intent. An
intent with slack in it is a mandate for an amount nobody agreed to.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from app.schemas import Cart, EnrolledCard, Payment, PurchaseIntent

#: How long a mandate stays spendable. Long enough to read an order summary
#: and think about it, short enough that an abandoned intent cannot be
#: redeemed an hour later.
INTENT_TTL_MINUTES = 30

#: The demo card. A real deployment enrols per customer; this POC has one
#: shopper, and 4242 is the universal test number precisely because it is
#: not anybody's card.
DEMO_LAST4 = "4242"

# In-memory, per process. Nothing here survives a restart, which is correct
# for a POC: a mandate that outlives the conversation that created it is a
# liability, not a feature.
_cards: dict[str, EnrolledCard] = {}
_intents: dict[str, PurchaseIntent] = {}


class PaymentError(RuntimeError):
    """A payment operation that cannot be performed.

    ``code`` is stable for the UI and tests; ``message`` is for a person.
    """

    def __init__(self, message: str, code: str = "payment_error") -> None:
        super().__init__(message)
        self.message = message
        self.code = code


def reset() -> None:
    """Forget every card and intent. Tests only."""
    _cards.clear()
    _intents.clear()


def _now() -> datetime:
    return datetime.now(timezone.utc)


# ===========================================================================
# Cards
# ===========================================================================


def enroll(customer_id: str = "demo") -> EnrolledCard:
    """Tokenise a card for this customer. Idempotent.

    In a real integration this is where a PAN would be exchanged for a
    token, and the PAN would never reach us. Here there is no PAN at all -
    the token is generated, which is the same shape with none of the risk.
    """
    existing = _cards.get(customer_id)
    if existing is not None:
        return existing

    card = EnrolledCard(
        token_ref=f"tok_mock_{uuid.uuid4().hex[:12]}",
        brand="Visa",
        last4=DEMO_LAST4,
        expiry="12/29",
        cardholder="Demo Customer",
    )
    _cards[customer_id] = card
    return card


def get_card(customer_id: str = "demo") -> EnrolledCard:
    """The enrolled card, enrolling on first use."""
    return _cards.get(customer_id) or enroll(customer_id)


# ===========================================================================
# Intents
# ===========================================================================


def create_intent(
    session_id: str,
    cart: Cart,
    constraints: dict[str, Any] | None = None,
) -> PurchaseIntent:
    """Create a spending mandate from an approved cart.

    Called when Gate 1 returns approve, and only then. The ceiling is the
    cart total the shopper was shown - no more.

    Any intent already open for this session is cancelled first. A session
    with two live mandates is a session that can be charged twice.
    """
    if cart.is_empty:
        raise PaymentError(
            "Cannot create a purchase intent for an empty cart.", code="empty_cart"
        )

    previous = open_intent_for(session_id)
    if previous is not None:
        cancel_intent(previous.intent_id, reason="superseded by a new approval")

    intent = PurchaseIntent(
        session_id=session_id,
        items=list(cart.lines),
        # The number on the approval card, including delivery.
        max_amount_pence=cart.total_pence,
        constraints=constraints or {},
        expires_at=_now() + timedelta(minutes=INTENT_TTL_MINUTES),
        status="open",
    )
    _intents[intent.intent_id] = intent
    return intent


def get_intent(intent_id: str) -> PurchaseIntent:
    intent = _intents.get(intent_id)
    if intent is None:
        raise PaymentError(f"No purchase intent {intent_id}.", code="unknown_intent")
    return intent


def open_intent_for(session_id: str) -> PurchaseIntent | None:
    """The live mandate for this session, if there is one.

    Expired intents are not returned: an abandoned approval must not be
    spendable later just because nobody cancelled it.
    """
    for intent in _intents.values():
        if intent.session_id != session_id or intent.status != "open":
            continue
        if is_expired(intent):
            continue
        return intent
    return None


def is_expired(intent: PurchaseIntent) -> bool:
    return intent.expires_at is not None and _now() > intent.expires_at


def update_intent(intent_id: str, cart: Cart) -> PurchaseIntent:
    """Re-issue the mandate for a changed cart.

    "Something cheaper" or a Gate 1 edit lands here. The ceiling moves to the
    new total in both directions - this is not a way to raise the limit
    quietly, because an update only ever happens where the shopper has just
    been shown the new figure.
    """
    intent = get_intent(intent_id)
    if intent.status != "open":
        raise PaymentError(
            f"Purchase intent {intent_id} is {intent.status} and cannot be changed.",
            code="intent_not_open",
        )
    if is_expired(intent):
        raise PaymentError(
            f"Purchase intent {intent_id} expired. The shopper must approve again.",
            code="intent_expired",
        )

    updated = intent.model_copy(
        update={
            "items": list(cart.lines),
            "max_amount_pence": cart.total_pence,
            "expires_at": _now() + timedelta(minutes=INTENT_TTL_MINUTES),
        }
    )
    _intents[intent_id] = updated
    return updated


def cancel_intent(intent_id: str, reason: str = "cancelled by the shopper") -> PurchaseIntent:
    """Void a mandate. Rejecting at either gate ends up here.

    Cancelling an already-cancelled intent is not an error: a reject
    arriving twice should be a no-op, not a crash.
    """
    intent = get_intent(intent_id)
    if intent.status == "closed":
        raise PaymentError(
            f"Purchase intent {intent_id} is already closed and was paid.",
            code="intent_closed",
        )

    cancelled = intent.model_copy(
        update={"status": "cancelled", "constraints": {**intent.constraints, "cancel_reason": reason}}
    )
    _intents[intent_id] = cancelled
    return cancelled


# ===========================================================================
# Checks that step 37 will depend on
# ===========================================================================


def check_within_limit(intent: PurchaseIntent, cart: Cart) -> list[str]:
    """Reasons this cart cannot be paid for under this mandate.

    Empty list means it can. Separated from the payment itself so the UI can
    disable Confirm before anyone clicks it, and so the same rule is applied
    in both places rather than written twice.
    """
    problems: list[str] = []

    if intent.status != "open":
        problems.append(f"The approval is {intent.status}.")
    if is_expired(intent):
        problems.append("The approval has expired.")
    if cart.is_empty:
        problems.append("The cart is empty.")
    if cart.total_pence > intent.max_amount_pence:
        from app.schemas import format_pence

        over = cart.total_pence - intent.max_amount_pence
        problems.append(
            f"The total is {format_pence(over)} more than the "
            f"{format_pence(intent.max_amount_pence)} that was approved."
        )
    return problems


# ===========================================================================
# Payment
# ===========================================================================

#: A total ending in these pence is declined. From the design - but note it
#: is currently unreachable: every catalogue price ends in .00, .50, .95 or
#: .99 and delivery is .00 or .99, so no sum of them lands on .13. Kept
#: because it costs nothing and becomes live if prices change.
#:
#: ``PAYMENT_SIM_FORCE`` is the trigger that actually works. A failure path
#: that cannot be demonstrated has not really been built.
DECLINE_SUFFIX = 13


def get_token(intent_id: str, approvals: dict[str, Any] | None) -> str:
    """Retrieve payment credentials. **Requires a recorded Gate 2 approval.**

    This is the narrowest point in the whole system, and the place where
    design rule 1 stops being a prompt instruction and becomes a precondition
    in code. Everything upstream - routing, the approval card, the graph
    edges - can be wrong or bypassed, and a payment still cannot happen
    without an Approval object for gate 2 sitting in graph state.

    ``approvals`` is that state, passed in rather than read from a global, so
    a caller cannot satisfy this by arranging for the right thing to be true
    somewhere else.
    """
    intent = get_intent(intent_id)

    record = (approvals or {}).get("gate2")
    decision = getattr(record, "decision", None) if record is not None else None
    if decision != "approve":
        raise PaymentError(
            "No Gate 2 approval is recorded for this session, so payment "
            "credentials cannot be retrieved.",
            code="not_approved",
        )

    if intent.status != "open":
        raise PaymentError(
            f"Purchase intent {intent_id} is {intent.status}.",
            code="intent_not_open",
        )
    if is_expired(intent):
        raise PaymentError(
            "The approval expired before payment. The shopper must approve again.",
            code="intent_expired",
        )

    return get_card().token_ref


def process(intent_id: str, cart: Cart, token_ref: str | None) -> Payment:
    """Run the mock merchant checks and return the outcome.

    Never raises for a business decline - a declined card is an outcome, not
    an error, and the difference matters to the caller. It does raise if the
    intent itself is unknown, because that is a programming fault.

    Checks, in order:
      1. a token was supplied
      2. the total is within the approved ceiling
      3. every line is still in stock
      4. the demo decline value
    """
    intent = get_intent(intent_id)

    if not token_ref:
        return Payment(
            intent_id=intent_id,
            token_ref="(none)",
            status="error",
            message="No payment token was supplied.",
        )
    if token_ref != get_card().token_ref:
        return Payment(
            intent_id=intent_id,
            token_ref=token_ref,
            status="error",
            message="The payment token is not recognised.",
        )

    masked = f"{token_ref[:13]}...{get_card().last4}"

    from app.config import settings

    if settings.PAYMENT_SIM_FORCE == "decline":
        return Payment(
            intent_id=intent_id, token_ref=masked, status="declined",
            message="The card was declined. (Forced by PAYMENT_SIM_FORCE.)",
        )
    if settings.PAYMENT_SIM_FORCE == "error":
        return Payment(
            intent_id=intent_id, token_ref=masked, status="error",
            message="The payment provider could not be reached. "
                    "(Forced by PAYMENT_SIM_FORCE.)",
        )

    limit_problems = check_within_limit(intent, cart)
    if limit_problems:
        return Payment(
            intent_id=intent_id,
            token_ref=masked,
            status="declined",
            message=limit_problems[0],
        )

    from app.services import cart_service

    stock_problems = cart_service.check_availability(cart)
    if stock_problems:
        return Payment(
            intent_id=intent_id,
            token_ref=masked,
            status="declined",
            message=stock_problems[0],
        )

    if cart.total_pence % 100 == DECLINE_SUFFIX:
        from app.schemas import format_pence

        return Payment(
            intent_id=intent_id,
            token_ref=masked,
            status="declined",
            message=(
                f"The card was declined for {format_pence(cart.total_pence)}. "
                "Try another card."
            ),
        )

    return Payment(
        intent_id=intent_id,
        token_ref=masked,
        status="captured",
        message="Simulated payment - no money moved.",
    )


def confirm(intent_id: str, cart: Cart, payment: Payment) -> PurchaseIntent:
    """Close the mandate and take the stock. Only for a captured payment.

    Writing the order is ``services/orders.py``'s job; this closes the
    payment side so a mandate cannot be spent twice.
    """
    if payment.status != "captured":
        raise PaymentError(
            f"Cannot confirm a payment that was {payment.status}.",
            code="not_captured",
        )

    intent = get_intent(intent_id)
    if intent.status != "open":
        raise PaymentError(
            f"Purchase intent {intent_id} is {intent.status} and cannot be "
            "confirmed again.",
            code="intent_not_open",
        )

    from app.services import catalog

    for line in cart.lines:
        catalog.decrement_stock(line.product_id, line.size, line.qty)

    closed = intent.model_copy(update={"status": "closed"})
    _intents[intent_id] = closed
    return closed


def describe(intent: PurchaseIntent) -> str:
    """One line for the trace."""
    from app.schemas import format_pence

    state = intent.status
    if intent.status == "open" and is_expired(intent):
        state = "expired"
    return (
        f"{intent.intent_id} [{state}] up to "
        f"{format_pence(intent.max_amount_pence)} for {len(intent.items)} line(s)"
    )
