"""Orders: the only state that outlives the process.

Two things matter here. The write must be atomic, because the alternative to
"either the old file or the new one" is "a truncated fragment and every
order ever placed is gone". And an order must carry proof of consent, since
a record of a purchase nobody approved is worse than no record.

Every test uses a temporary data directory, so the real orders.json is never
touched.
"""

from __future__ import annotations

import json

import pytest

from app.schemas import Approval, Cart, Payment
from app.services import cart_service, orders


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    """Point the order writer at a throwaway directory."""
    import app.config

    monkeypatch.setattr(
        app.config,
        "settings",
        app.config.settings.model_copy(update={"DATA_DIR": str(tmp_path)}),
    )
    monkeypatch.setattr(orders, "settings", app.config.settings, raising=False)
    # settings.data_path resolves DATA_DIR against BACKEND_DIR, so use an
    # absolute override instead.
    monkeypatch.setattr(orders, "_path", lambda: tmp_path / "orders.json")
    return tmp_path


@pytest.fixture
def cart() -> Cart:
    return cart_service.add_line(
        Cart(session_id="s_test"), "P-002", "L", "blue", 1, source="agent"
    )


@pytest.fixture
def approvals() -> dict[str, Approval]:
    return {
        "gate1": Approval(gate=1, decision="approve"),
        "gate2": Approval(gate=2, decision="approve"),
    }


@pytest.fixture
def captured(cart) -> Payment:
    return Payment(
        intent_id="pi_mock_test",
        token_ref="tok_mock_abc...4242",
        status="captured",
        message="Simulated payment - no money moved.",
    )


# ===========================================================================
# A missing file is not an error
# ===========================================================================


class TestEmptyState:
    def test_no_file_means_no_orders(self, data_dir):
        """orders.json is gitignored, so a fresh clone has none."""
        assert not (data_dir / "orders.json").exists()
        assert orders.load_orders() == []
        assert orders.count() == 0
        assert orders.orders_for_session("anyone") == []

    def test_the_first_write_creates_the_file(self, data_dir, cart, captured, approvals):
        orders.save_order("s_test", cart, captured, approvals)
        assert (data_dir / "orders.json").exists()
        assert orders.count() == 1

    def test_an_unknown_order_id_is_an_error(self, data_dir):
        with pytest.raises(orders.OrderError, match="No order"):
            orders.get_order("ORD-20260101-0001")


# ===========================================================================
# Consent
# ===========================================================================


class TestConsentIsRequired:
    def test_a_gate2_approval_is_mandatory(self, data_dir, cart, captured):
        """An order with no record of consent is worse than no order."""
        with pytest.raises(orders.OrderError, match="Gate 2 approval"):
            orders.save_order("s_test", cart, captured, {})
        assert orders.count() == 0

    @pytest.mark.parametrize("decision", ["reject", "edit"])
    def test_gate2_must_actually_say_approve(self, data_dir, cart, captured, decision):
        with pytest.raises(orders.OrderError):
            orders.save_order(
                "s_test", cart, captured,
                {"gate2": Approval(gate=2, decision=decision)},
            )

    def test_a_declined_payment_is_not_an_order(self, data_dir, cart, approvals):
        declined = Payment(intent_id="pi", token_ref="x", status="declined")
        with pytest.raises(orders.OrderError, match="declined"):
            orders.save_order("s_test", cart, declined, approvals)

    def test_an_empty_cart_is_not_an_order(self, data_dir, captured, approvals):
        with pytest.raises(orders.OrderError, match="no lines"):
            orders.save_order("s_test", Cart(session_id="s"), captured, approvals)

    def test_both_gate_timestamps_are_recorded(self, data_dir, cart, captured, approvals):
        order = orders.save_order("s_test", cart, captured, approvals)
        assert set(order.approvals) == {"gate1_at", "gate2_at"}
        assert order.approvals["gate1_at"] == approvals["gate1"].at
        assert order.approvals["gate2_at"] == approvals["gate2"].at


# ===========================================================================
# Content
# ===========================================================================


class TestOrderContent:
    def test_the_order_matches_the_cart(self, data_dir, cart, captured, approvals):
        order = orders.save_order("s_test", cart, captured, approvals)
        assert order.total_pence == cart.total_pence
        assert [line.product_id for line in order.lines] == \
               [line.product_id for line in cart.lines]
        assert order.delivery.option == cart.delivery.option

    def test_the_payment_reference_is_masked(self, data_dir, cart, captured, approvals):
        """A record of a purchase, not a credential."""
        order = orders.save_order("s_test", cart, captured, approvals)
        assert order.payment.simulated is True
        assert "..." in order.payment.token_ref

    def test_policies_shown_are_recorded(self, data_dir, cart, captured, approvals):
        order = orders.save_order(
            "s_test", cart, captured, approvals, policies_shown=["POL-01", "POL-04"]
        )
        assert order.policies_shown == ["POL-01", "POL-04"]

    def test_money_round_trips_exactly(self, data_dir, cart, captured, approvals):
        """Machine-written records hold integer pence, with a display field
        so the file still reads as money.

        Writing pounds and reading them back is what broke here first: a
        field that converts a number to pence cannot tell 89.99 (pounds from
        a file) from 8999 (pence from code), and would make the second one
        899900.
        """
        written = orders.save_order("s_test", cart, captured, approvals)
        raw = json.loads((data_dir / "orders.json").read_text(encoding="utf-8"))

        assert raw[0]["total_pence"] == 8999, "exact, unambiguous"
        assert raw[0]["total_display"] == "£89.99", "readable by a person"

        reread = orders.load_orders()[0]
        assert reread.total_pence == written.total_pence == 8999
        assert reread.lines[0].unit_price_pence == cart.lines[0].unit_price_pence

    def test_delivery_still_round_trips_through_pounds(self, data_dir, cart, captured, approvals):
        """DeliveryOption is hand-authored config, so it keeps the pounds
        form on the wire - and converts in both directions, which is why it
        survives the trip."""
        express = cart_service.set_delivery(cart, "express")
        orders.save_order("s_test", express, captured, approvals)
        raw = json.loads((data_dir / "orders.json").read_text(encoding="utf-8"))
        assert raw[0]["delivery"]["fee"] == 4.99
        assert orders.load_orders()[0].delivery.fee_pence == 499


# ===========================================================================
# Appending
# ===========================================================================


class TestAppending:
    def test_orders_accumulate(self, data_dir, cart, captured, approvals):
        for _ in range(3):
            orders.save_order("s_test", cart, captured, approvals)
        assert orders.count() == 3

    def test_ids_are_sequential_within_a_day(self, data_dir, cart, captured, approvals):
        ids = [
            orders.save_order("s_test", cart, captured, approvals).order_id
            for _ in range(3)
        ]
        suffixes = [int(i.rsplit("-", 1)[1]) for i in ids]
        assert suffixes == [1, 2, 3]
        assert all(i.startswith("ORD-") for i in ids)

    def test_sessions_are_separable(self, data_dir, cart, captured, approvals):
        orders.save_order("s_mine", cart, captured, approvals)
        other = cart.model_copy(update={"session_id": "s_yours"})
        orders.save_order("s_yours", other, captured, approvals)
        assert len(orders.orders_for_session("s_mine")) == 1
        assert len(orders.orders_for_session("s_yours")) == 1

    def test_an_earlier_order_survives_a_later_write(self, data_dir, cart, captured, approvals):
        first = orders.save_order("s_test", cart, captured, approvals)
        orders.save_order("s_test", cart, captured, approvals)
        assert orders.get_order(first.order_id).order_id == first.order_id


# ===========================================================================
# Not corrupting the file
# ===========================================================================


class TestAtomicWrite:
    def test_no_temp_files_are_left_behind(self, data_dir, cart, captured, approvals):
        orders.save_order("s_test", cart, captured, approvals)
        leftovers = list(data_dir.glob(".orders-*"))
        assert leftovers == [], f"temporary files remained: {leftovers}"

    def test_a_failed_write_leaves_the_old_file_intact(
        self, data_dir, cart, captured, approvals, monkeypatch
    ):
        """The reason for writing to a temp file and renaming.

        A rewrite-in-place that dies halfway leaves a truncated fragment and
        every order ever placed is gone.
        """
        first = orders.save_order("s_test", cart, captured, approvals)
        before = (data_dir / "orders.json").read_text(encoding="utf-8")

        def explode(*args, **kwargs):
            raise OSError("disk full")

        monkeypatch.setattr(orders.os, "replace", explode)
        with pytest.raises(OSError):
            orders.save_order("s_test", cart, captured, approvals)

        after = (data_dir / "orders.json").read_text(encoding="utf-8")
        assert after == before, "the existing file was damaged"
        assert orders.get_order(first.order_id)
        assert list(data_dir.glob(".orders-*")) == [], "a temp file was left behind"

    def test_a_corrupt_file_reports_clearly(self, data_dir):
        (data_dir / "orders.json").write_text("{not json", encoding="utf-8")
        with pytest.raises(orders.OrderError, match="not valid JSON"):
            orders.load_orders()

    def test_a_malformed_order_names_its_position(self, data_dir):
        (data_dir / "orders.json").write_text(
            json.dumps([{"order_id": "ORD-1", "session_id": "s"}]), encoding="utf-8"
        )
        with pytest.raises(orders.OrderError, match="Order 0"):
            orders.load_orders()


# ===========================================================================
# The delivery fee - the field that has already lost money twice
# ===========================================================================


class TestDeliveryFeeSurvivesDisk:
    """``fee_pence`` is aliased ``fee`` and holds pounds on the wire.

    Dumped under the field name, the key reads ``fee_pence`` while carrying
    4.99, so anything that believed the name would be out by a hundred. The
    express fee has already round-tripped as free delivery once (before
    ``populate_by_name``); these tests are what stops it happening a third
    time.
    """

    def test_express_fee_is_written_under_fee_and_read_back(
        self, data_dir, cart, captured, approvals
    ):
        express = cart_service.set_delivery(cart, "express")
        saved = orders.save_order("s_test", express, captured, approvals)
        assert saved.delivery.fee_pence == 499

        raw = json.loads((data_dir / "orders.json").read_text(encoding="utf-8"))
        delivery = raw[0]["delivery"]
        assert delivery["fee"] == 4.99, "pounds belong under the key 'fee'"
        assert "fee_pence" not in delivery, "a pence-named key must not hold pounds"
        assert delivery["fee_display"] == "\u00a34.99"

        reread = orders.get_order(saved.order_id)
        assert reread is not None
        assert reread.delivery.fee_pence == 499, "express delivery came back free"
        assert reread.delivery.option == "express"

    def test_the_total_includes_the_fee(self, data_dir, cart, captured, approvals):
        express = cart_service.set_delivery(cart, "express")
        saved = orders.save_order("s_test", express, captured, approvals)
        lines = sum(line.line_total_pence for line in saved.lines)
        assert saved.total_pence == lines + 499

    def test_a_legacy_record_keyed_fee_pence_still_reads(self, data_dir):
        """Records written before the key was corrected must not read as free."""
        from app.schemas import DeliveryOption

        option = DeliveryOption.model_validate(
            {"option": "express", "fee_pence": 4.99, "eta_days": "next working day"}
        )
        assert option.fee_pence == 499
