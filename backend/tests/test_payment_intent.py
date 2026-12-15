"""Purchase intents: the spending mandate created at Gate 1.

Design rule 5 is structural here rather than procedural - ``EnrolledCard``
has no field for a card number, so no careless code can put one into graph
state, a checkpoint or an order record.

The rest is about the ceiling: what it is, that it has no slack, and that an
abandoned or superseded mandate cannot be spent later.

The payment half (get_token, process, confirm) arrives at step 37, once
Gate 2 exists to be checked against.
"""

from __future__ import annotations

from datetime import timedelta

import pytest

from app.schemas import Cart, EnrolledCard, format_pence
from app.services import cart_service as cart_svc
from app.services import payment_sim


@pytest.fixture(autouse=True)
def clean():
    payment_sim.reset()
    yield
    payment_sim.reset()


@pytest.fixture
def cart() -> Cart:
    return cart_svc.add_line(
        Cart(session_id="s_test"), "P-002", "L", "blue", 1, source="agent"
    )


# ===========================================================================
# Design rule 5
# ===========================================================================


class TestNoCardData:
    def test_the_model_cannot_hold_a_card_number(self):
        """Not "we don't populate it" - there is no field to populate."""
        fields = set(EnrolledCard.model_fields)
        for forbidden in ("pan", "card_number", "number", "cvv", "cvc", "security_code"):
            assert forbidden not in fields

    def test_enrolment_yields_a_token_not_a_card(self):
        card = payment_sim.enroll()
        assert card.token_ref.startswith("tok_mock_")
        assert card.last4 == "4242"
        assert card.masked == "Visa •••• 4242"

    def test_enrolment_is_idempotent(self):
        assert payment_sim.enroll().token_ref == payment_sim.enroll().token_ref

    def test_the_token_is_all_the_agent_ever_sees(self):
        card = payment_sim.get_card()
        serialised = card.model_dump_json()
        assert "4242" in serialised, "the last four are shown deliberately"
        assert len(card.last4) == 4


# ===========================================================================
# Creating a mandate
# ===========================================================================


class TestCreateIntent:
    def test_ceiling_is_the_approved_total(self, cart):
        """OQ-9: the number the shopper was looking at when they approved,
        not a budget multiplied by a quantity."""
        intent = payment_sim.create_intent("s_test", cart)
        assert intent.max_amount_pence == cart.total_pence
        assert intent.status == "open"
        assert len(intent.items) == 1

    def test_ceiling_includes_delivery(self, cart):
        express = cart_svc.set_delivery(cart, "express")
        intent = payment_sim.create_intent("s_test", express)
        assert intent.max_amount_pence == express.subtotal_pence + 499

    def test_there_is_no_headroom(self, cart):
        """An intent with slack is a mandate for an amount nobody agreed to."""
        intent = payment_sim.create_intent("s_test", cart)
        assert intent.max_amount_pence == cart.total_pence
        bigger = cart_svc.update_line(cart, cart.lines[0].line_id, qty=2)
        assert payment_sim.check_within_limit(intent, bigger)

    def test_empty_cart_is_refused(self):
        with pytest.raises(payment_sim.PaymentError) as caught:
            payment_sim.create_intent("s_test", Cart(session_id="s_test"))
        assert caught.value.code == "empty_cart"

    def test_a_new_approval_supersedes_the_previous_mandate(self, cart):
        """A session with two live mandates can be charged twice."""
        first = payment_sim.create_intent("s_test", cart)
        second = payment_sim.create_intent("s_test", cart)
        assert payment_sim.get_intent(first.intent_id).status == "cancelled"
        assert payment_sim.open_intent_for("s_test").intent_id == second.intent_id

    def test_sessions_do_not_share_mandates(self, cart):
        mine = payment_sim.create_intent("s_mine", cart)
        payment_sim.create_intent("s_yours", cart.model_copy(update={"session_id": "s_yours"}))
        assert payment_sim.open_intent_for("s_mine").intent_id == mine.intent_id


# ===========================================================================
# Changing and ending one
# ===========================================================================


class TestUpdateAndCancel:
    def test_update_moves_the_ceiling_to_the_new_total(self, cart):
        intent = payment_sim.create_intent("s_test", cart)
        bigger = cart_svc.update_line(cart, cart.lines[0].line_id, qty=2)
        updated = payment_sim.update_intent(intent.intent_id, bigger)
        assert updated.max_amount_pence == bigger.total_pence
        assert payment_sim.check_within_limit(updated, bigger) == []

    def test_update_can_lower_the_ceiling_too(self, cart):
        """"Something cheaper" is an update, not only an increase."""
        bigger = cart_svc.update_line(cart, cart.lines[0].line_id, qty=3)
        intent = payment_sim.create_intent("s_test", bigger)
        updated = payment_sim.update_intent(intent.intent_id, cart)
        assert updated.max_amount_pence < intent.max_amount_pence

    def test_cancel_voids_the_mandate(self, cart):
        intent = payment_sim.create_intent("s_test", cart)
        cancelled = payment_sim.cancel_intent(intent.intent_id, reason="rejected at gate 1")
        assert cancelled.status == "cancelled"
        assert cancelled.constraints["cancel_reason"] == "rejected at gate 1"
        assert payment_sim.open_intent_for("s_test") is None

    def test_cancelling_twice_is_not_an_error(self, cart):
        """A reject arriving twice should be a no-op, not a crash."""
        intent = payment_sim.create_intent("s_test", cart)
        payment_sim.cancel_intent(intent.intent_id)
        assert payment_sim.cancel_intent(intent.intent_id).status == "cancelled"

    def test_a_cancelled_mandate_cannot_be_updated(self, cart):
        intent = payment_sim.create_intent("s_test", cart)
        payment_sim.cancel_intent(intent.intent_id)
        with pytest.raises(payment_sim.PaymentError) as caught:
            payment_sim.update_intent(intent.intent_id, cart)
        assert caught.value.code == "intent_not_open"

    def test_unknown_intent(self, cart):
        with pytest.raises(payment_sim.PaymentError) as caught:
            payment_sim.get_intent("pi_mock_nope")
        assert caught.value.code == "unknown_intent"


# ===========================================================================
# Expiry
# ===========================================================================


class TestExpiry:
    def _expire(self, intent):
        from app.services.payment_sim import _intents, _now

        stale = intent.model_copy(update={"expires_at": _now() - timedelta(minutes=1)})
        _intents[intent.intent_id] = stale
        return stale

    def test_a_fresh_mandate_is_not_expired(self, cart):
        assert not payment_sim.is_expired(payment_sim.create_intent("s_test", cart))

    def test_an_abandoned_mandate_stops_being_spendable(self, cart):
        """Nobody cancelled it; it must still not be redeemable later."""
        intent = self._expire(payment_sim.create_intent("s_test", cart))
        assert payment_sim.is_expired(intent)
        assert payment_sim.open_intent_for("s_test") is None
        assert "expired" in " ".join(payment_sim.check_within_limit(intent, cart))

    def test_an_expired_mandate_cannot_be_updated(self, cart):
        intent = self._expire(payment_sim.create_intent("s_test", cart))
        with pytest.raises(payment_sim.PaymentError) as caught:
            payment_sim.update_intent(intent.intent_id, cart)
        assert caught.value.code == "intent_expired"


# ===========================================================================
# The limit check step 37 will depend on
# ===========================================================================


class TestLimitCheck:
    def test_a_matching_cart_passes(self, cart):
        intent = payment_sim.create_intent("s_test", cart)
        assert payment_sim.check_within_limit(intent, cart) == []

    def test_a_cheaper_cart_passes(self, cart):
        bigger = cart_svc.update_line(cart, cart.lines[0].line_id, qty=2)
        intent = payment_sim.create_intent("s_test", bigger)
        assert payment_sim.check_within_limit(intent, cart) == []

    def test_going_over_names_the_amount(self, cart):
        """The shopper raised the quantity at a Gate 1 edit."""
        intent = payment_sim.create_intent("s_test", cart)
        bigger = cart_svc.update_line(cart, cart.lines[0].line_id, qty=2)
        problems = payment_sim.check_within_limit(intent, bigger)
        assert problems
        over = bigger.total_pence - intent.max_amount_pence
        assert format_pence(over) in problems[0]
        assert format_pence(intent.max_amount_pence) in problems[0]

    def test_switching_to_express_can_break_the_limit(self, cart):
        """Delivery is part of the approved total, so changing it matters."""
        intent = payment_sim.create_intent("s_test", cart)
        express = cart_svc.set_delivery(cart, "express")
        assert payment_sim.check_within_limit(intent, express)

    def test_cancelled_and_empty_are_both_caught(self, cart):
        intent = payment_sim.create_intent("s_test", cart)
        payment_sim.cancel_intent(intent.intent_id)
        problems = payment_sim.check_within_limit(
            payment_sim.get_intent(intent.intent_id), Cart(session_id="s_test")
        )
        assert any("cancelled" in p for p in problems)
        assert any("empty" in p for p in problems)


# ===========================================================================
# Step 37's half is genuinely absent
# ===========================================================================


def test_the_payment_half_is_not_implemented_yet():
    """get_token must refuse without a recorded Gate 2 approval, and that
    gate does not exist yet. A guard written against a condition nothing can
    produce is a guard nobody has tested."""
    for name in ("get_token", "process", "confirm"):
        assert not hasattr(payment_sim, name), f"{name} arrives at step 37"
    for name in ("enroll", "create_intent", "update_intent", "cancel_intent"):
        assert hasattr(payment_sim, name)
