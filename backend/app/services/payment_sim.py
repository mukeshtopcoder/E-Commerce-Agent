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
    get_token       retrieve credentials, after Gate 2   step 37
    process         run the mock payment                 step 37
    confirm         save the order                       step 37

The second half is deliberately absent. ``get_token`` must refuse unless the
Gate 2 approval is recorded in graph state, and that gate does not exist yet
- writing the guard now would mean writing it against a condition nothing
can produce, which is how guards end up untested and wrong.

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

from app.schemas import Cart, EnrolledCard, PurchaseIntent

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
