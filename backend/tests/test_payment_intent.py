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
# Authorisation: the narrowest point in the system
# ===========================================================================


APPROVED = {"gate2": None}  # replaced in the fixture below


@pytest.fixture
def approved():
    from app.schemas import Approval

    return {"gate2": Approval(gate=2, decision="approve")}


class TestGetTokenRequiresApproval:
    """Design rule 1 stops being a prompt instruction here and becomes a
    precondition. Everything upstream - routing, the approval card, the graph
    edges - can be wrong or bypassed, and payment still cannot happen without
    an Approval for gate 2 in graph state."""

    @pytest.mark.parametrize(
        "approvals, why",
        [
            (None, "no approvals at all"),
            ({}, "an empty approvals dict"),
            ({"gate1": "approve"}, "only Gate 1"),
            ({"gate2": None}, "a null Gate 2 record"),
        ],
    )
    def test_refused_without_a_gate2_approval(self, cart, approvals, why):
        intent = payment_sim.create_intent("s_test", cart)
        with pytest.raises(payment_sim.PaymentError) as caught:
            payment_sim.get_token(intent.intent_id, approvals)
        assert caught.value.code == "not_approved", why

    @pytest.mark.parametrize("decision", ["reject", "edit"])
    def test_refused_unless_the_decision_was_approve(self, cart, decision):
        """An edit at Gate 2 means "take me back to the cart", not "charge me"."""
        from app.schemas import Approval

        intent = payment_sim.create_intent("s_test", cart)
        with pytest.raises(payment_sim.PaymentError) as caught:
            payment_sim.get_token(
                intent.intent_id, {"gate2": Approval(gate=2, decision=decision)}
            )
        assert caught.value.code == "not_approved"

    def test_granted_with_an_approval(self, cart, approved):
        intent = payment_sim.create_intent("s_test", cart)
        token = payment_sim.get_token(intent.intent_id, approved)
        assert token == payment_sim.get_card().token_ref

    def test_refused_after_the_mandate_expires(self, cart, approved):
        from datetime import timedelta
        from app.services.payment_sim import _intents, _now

        intent = payment_sim.create_intent("s_test", cart)
        _intents[intent.intent_id] = intent.model_copy(
            update={"expires_at": _now() - timedelta(minutes=1)}
        )
        with pytest.raises(payment_sim.PaymentError) as caught:
            payment_sim.get_token(intent.intent_id, approved)
        assert caught.value.code == "intent_expired"

    def test_refused_after_the_mandate_is_cancelled(self, cart, approved):
        intent = payment_sim.create_intent("s_test", cart)
        payment_sim.cancel_intent(intent.intent_id)
        with pytest.raises(payment_sim.PaymentError) as caught:
            payment_sim.get_token(intent.intent_id, approved)
        assert caught.value.code == "intent_not_open"


# ===========================================================================
# Processing
# ===========================================================================


class TestProcess:
    def test_a_matching_cart_is_captured(self, cart, approved):
        intent = payment_sim.create_intent("s_test", cart)
        token = payment_sim.get_token(intent.intent_id, approved)
        payment = payment_sim.process(intent.intent_id, cart, token)
        assert payment.status == "captured"
        assert payment.simulated is True
        assert "no money moved" in payment.message

    def test_the_token_is_masked_in_the_record(self, cart, approved):
        """The order record keeps a reference, not a credential."""
        intent = payment_sim.create_intent("s_test", cart)
        token = payment_sim.get_token(intent.intent_id, approved)
        payment = payment_sim.process(intent.intent_id, cart, token)
        assert payment.token_ref != token
        assert payment.token_ref.endswith("4242")
        assert "..." in payment.token_ref

    @pytest.mark.parametrize(
        "token, expected",
        [(None, "error"), ("", "error"), ("tok_mock_forged", "error")],
    )
    def test_a_bad_token_is_an_error_not_a_decline(self, cart, token, expected):
        """A declined card and a broken integration are different problems."""
        intent = payment_sim.create_intent("s_test", cart)
        assert payment_sim.process(intent.intent_id, cart, token).status == expected

    def test_over_the_ceiling_is_declined(self, cart, approved):
        from app.services import cart_service

        intent = payment_sim.create_intent("s_test", cart)
        token = payment_sim.get_token(intent.intent_id, approved)
        bigger = cart_service.update_line(cart, cart.lines[0].line_id, qty=2)
        payment = payment_sim.process(intent.intent_id, bigger, token)
        assert payment.status == "declined"
        assert "approved" in payment.message

    def test_out_of_stock_is_declined(self, cart, approved):
        """Stock moves between approval and confirmation."""
        intent = payment_sim.create_intent("s_test", cart)
        token = payment_sim.get_token(intent.intent_id, approved)
        stale = cart.model_copy(update={
            "lines": [cart.lines[0].model_copy(update={"size": "M"})]
        })
        payment = payment_sim.process(intent.intent_id, stale, token)
        assert payment.status == "declined"
        assert "out of stock" in payment.message

    def test_a_decline_does_not_raise(self, cart, approved):
        """A declined card is an outcome, not an exception."""
        from app.services import cart_service

        intent = payment_sim.create_intent("s_test", cart)
        token = payment_sim.get_token(intent.intent_id, approved)
        bigger = cart_service.update_line(cart, cart.lines[0].line_id, qty=2)
        payment_sim.process(intent.intent_id, bigger, token)  # must not raise


class TestForcedFailure:
    """The design's magic value - a total ending in .13 - cannot be reached:
    every catalogue price ends in .00, .50, .95 or .99 and delivery is .00 or
    .99. A failure path nobody can trigger has not really been built, so
    there is a flag that works."""

    def test_the_magic_total_is_unreachable_with_this_catalogue(self):
        from app.services import catalog

        endings = {p.price_pence % 100 for p in catalog.all_products()}
        assert payment_sim.DECLINE_SUFFIX not in endings
        assert endings <= {0, 50, 95, 99}

    @pytest.mark.parametrize("force, status", [("decline", "declined"), ("error", "error")])
    def test_the_flag_triggers_the_failure(self, cart, approved, monkeypatch, force, status):
        """Settings is frozen, so the object is replaced rather than poked.

        payment_sim imports it inside the function, so it picks up the
        swap - and the frozen config stays frozen, which is the point of
        it being frozen.
        """
        import app.config

        monkeypatch.setattr(
            app.config,
            "settings",
            app.config.settings.model_copy(update={"PAYMENT_SIM_FORCE": force}),
        )
        intent = payment_sim.create_intent("s_test", cart)
        token = payment_sim.get_token(intent.intent_id, approved)
        payment = payment_sim.process(intent.intent_id, cart, token)
        assert payment.status == status
        assert "PAYMENT_SIM_FORCE" in payment.message


# ===========================================================================
# Confirming
# ===========================================================================


class TestConfirm:
    def test_stock_is_taken_and_the_mandate_closed(self, cart, approved):
        from app.services import catalog

        catalog.reset_cache()
        before = catalog.get_product("P-002").stock_for("L")

        intent = payment_sim.create_intent("s_test", cart)
        token = payment_sim.get_token(intent.intent_id, approved)
        payment = payment_sim.process(intent.intent_id, cart, token)
        closed = payment_sim.confirm(intent.intent_id, cart, payment)

        assert closed.status == "closed"
        assert catalog.get_product("P-002").stock_for("L") == before - 1
        catalog.reset_cache()

    def test_a_closed_mandate_cannot_be_spent_again(self, cart, approved):
        from app.services import catalog

        catalog.reset_cache()
        intent = payment_sim.create_intent("s_test", cart)
        token = payment_sim.get_token(intent.intent_id, approved)
        payment = payment_sim.process(intent.intent_id, cart, token)
        payment_sim.confirm(intent.intent_id, cart, payment)

        with pytest.raises(payment_sim.PaymentError) as caught:
            payment_sim.confirm(intent.intent_id, cart, payment)
        assert caught.value.code == "intent_not_open"

        with pytest.raises(payment_sim.PaymentError):
            payment_sim.get_token(intent.intent_id, approved)
        catalog.reset_cache()

    def test_a_declined_payment_cannot_be_confirmed(self, cart):
        from app.schemas import Payment

        intent = payment_sim.create_intent("s_test", cart)
        declined = Payment(intent_id=intent.intent_id, token_ref="x", status="declined")
        with pytest.raises(payment_sim.PaymentError) as caught:
            payment_sim.confirm(intent.intent_id, cart, declined)
        assert caught.value.code == "not_captured"

    def test_stock_cannot_go_negative(self):
        """If this ever fires, something sold stock it did not have, and a
        loud failure beats a silently impossible inventory."""
        from app.services import catalog

        catalog.reset_cache()
        with pytest.raises(catalog.CatalogueError, match="did not have"):
            catalog.decrement_stock("P-002", "L", 999)
        catalog.reset_cache()
