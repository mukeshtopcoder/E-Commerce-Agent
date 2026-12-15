"""The cart service: arithmetic, and refusing to trust its inputs.

Design rules 3 and 4 live here, so these tests are about what the cart will
*not* do: take a price from a caller, let a total be written, accept a size
that does not exist, or carry a stale price into a payment.

No embedding model needed - everything here is catalogue lookups and integer
arithmetic, so the whole file runs in milliseconds.
"""

from __future__ import annotations

import pytest

from app.schemas import Cart, format_pence
from app.services import cart_service as cart_svc
from app.services import catalog


@pytest.fixture
def empty() -> Cart:
    return Cart(session_id="s_test")


# ===========================================================================
# Design rule 3: prices come from the catalogue
# ===========================================================================


class TestPricesComeFromTheCatalogue:
    def test_unit_price_is_read_not_supplied(self, empty):
        cart = cart_svc.add_line(empty, "P-002", "L", "blue", 1)
        assert cart.lines[0].unit_price_pence == catalog.get_product("P-002").price_pence

    def test_there_is_no_way_to_pass_a_price(self):
        """Not a convention - the parameter does not exist."""
        import inspect

        params = inspect.signature(cart_svc.add_line).parameters
        assert not any("price" in p for p in params)

    def test_totals_are_computed_not_stored(self):
        """No field to write a wrong total into."""
        assert "total_pence" not in Cart.model_fields
        assert "subtotal_pence" not in Cart.model_fields

    def test_integer_pence_arithmetic(self, empty):
        cart = cart_svc.add_line(empty, "P-002", "L", "blue", 3)
        assert cart.subtotal_pence == 26997
        assert format_pence(cart.subtotal_pence) == "£269.97"
        assert isinstance(cart.subtotal_pence, int)

    def test_delivery_is_added_to_the_total(self, empty):
        cart = cart_svc.set_delivery(
            cart_svc.add_line(empty, "P-002", "L", "blue", 3), "express"
        )
        assert cart.total_pence == cart.subtotal_pence + 499


# ===========================================================================
# Design rule 4: never trust input
# ===========================================================================


class TestValidation:
    @pytest.mark.parametrize(
        "args, field, phrase",
        [
            (("P-999", "L", "blue", 1), "product_id", "not a product"),
            (("P-002", "XXL", "blue", 1), "size", "does not come in size"),
            (("P-002", "L", "purple", 1), "colour", "does not come in purple"),
            (("P-002", "M", "blue", 1), "size", "out of stock"),
            (("P-002", "XL", "blue", 5), "qty", "Only 2 left"),
            (("P-002", "L", "blue", 0), "qty", "at least 1"),
            (("P-002", "L", "blue", 99), "qty", "only sell"),
        ],
    )
    def test_bad_selections_are_refused_with_a_usable_reason(
        self, empty, args, field, phrase
    ):
        with pytest.raises(cart_svc.CartError) as caught:
            cart_svc.add_line(empty, *args)
        assert caught.value.field == field
        assert phrase in caught.value.message

    @pytest.mark.parametrize("spelling", ["blue", "Blue", "BLUE", " blue "])
    def test_colour_matching_is_forgiving_but_normalises(self, empty, spelling):
        cart = cart_svc.add_line(empty, "P-002", "L", spelling, 1)
        assert cart.lines[0].colour == "blue"

    def test_stock_is_checked_across_the_whole_cart(self, empty):
        """Two adds must not each pass a check their total would fail.

        This merges into one line, so the ask is "set this line to 3" and the
        message is about the total rather than an increment.
        """
        assert catalog.get_product("P-002").stock_for("XL") == 2
        cart = cart_svc.add_line(empty, "P-002", "XL", "blue", 2)
        with pytest.raises(cart_svc.CartError, match="Only 2 left"):
            cart_svc.add_line(cart, "P-002", "XL", "blue", 1)

    def test_other_lines_of_the_same_size_consume_stock(self, empty):
        """Overselling by splitting across colours.

        Stock is held per size, not per size and colour, so a second line in
        another colour draws on the same units. Without this check, 2 units
        of XL could be sold as "2 blue" plus "1 black" - three units from a
        stock of two, with every individual check passing.
        """
        cart = cart_svc.add_line(empty, "P-002", "XL", "blue", 2)
        with pytest.raises(cart_svc.CartError, match="already have 2"):
            cart_svc.add_line(cart, "P-002", "XL", "black", 1)

    def test_a_legitimate_split_across_colours_still_works(self, empty):
        """The fix must not block buying one of each within stock."""
        cart = cart_svc.add_line(empty, "P-002", "XL", "blue", 1)
        cart = cart_svc.add_line(cart, "P-002", "XL", "black", 1)
        assert len(cart.lines) == 2
        assert sum(line.qty for line in cart.lines) == 2

    def test_cart_size_is_bounded(self, empty):
        assert cart_svc.MAX_LINES == 20
        assert cart_svc.MAX_QTY_PER_LINE == 10


# ===========================================================================
# Lines
# ===========================================================================


class TestLines:
    def test_same_selection_merges(self, empty):
        cart = cart_svc.add_line(empty, "P-002", "L", "blue", 1)
        cart = cart_svc.add_line(cart, "P-002", "L", "blue", 2)
        assert len(cart.lines) == 1
        assert cart.lines[0].qty == 3

    def test_different_selection_is_a_new_line(self, empty):
        cart = cart_svc.add_line(empty, "P-002", "L", "blue", 1)
        cart = cart_svc.add_line(cart, "P-002", "S", "black", 1)
        assert len(cart.lines) == 2
        assert len({line.line_id for line in cart.lines}) == 2

    def test_source_distinguishes_agent_from_shopper(self, empty):
        cart = cart_svc.add_line(empty, "P-002", "L", "blue", 1, source="agent")
        cart = cart_svc.add_line(cart, "P-001", "M", "black", 1, source="shopper")
        assert {line.source for line in cart.lines} == {"agent", "shopper"}

    def test_remove(self, empty):
        cart = cart_svc.add_line(empty, "P-002", "L", "blue", 1)
        assert cart_svc.remove_line(cart, cart.lines[0].line_id).is_empty

    def test_remove_unknown_line(self, empty):
        with pytest.raises(cart_svc.CartError, match="No cart line"):
            cart_svc.remove_line(empty, "nope")

    def test_carts_are_immutable(self, empty):
        first = cart_svc.add_line(empty, "P-002", "L", "blue", 1)
        second = cart_svc.add_line(first, "P-001", "M", "black", 1)
        assert len(empty.lines) == 0
        assert len(first.lines) == 1
        assert len(second.lines) == 2


# ===========================================================================
# The Gate 1 edit path
# ===========================================================================


class TestEditing:
    def test_edit_revalidates_and_reprices(self, empty):
        cart = cart_svc.add_line(empty, "P-002", "L", "blue", 1, source="agent")
        edited = cart_svc.update_line(cart, cart.lines[0].line_id, size="S", qty=2)
        assert edited.lines[0].size == "S"
        assert edited.lines[0].qty == 2
        assert edited.lines[0].unit_price_pence == catalog.get_product("P-002").price_pence

    def test_edit_to_an_unavailable_size_is_refused(self, empty):
        """The Gate 1 payload comes from a browser and is not trusted."""
        cart = cart_svc.add_line(empty, "P-002", "L", "blue", 1)
        with pytest.raises(cart_svc.CartError, match="out of stock in size M"):
            cart_svc.update_line(cart, cart.lines[0].line_id, size="M")

    def test_edit_beyond_stock_is_refused(self, empty):
        cart = cart_svc.add_line(empty, "P-002", "XL", "blue", 1)
        with pytest.raises(cart_svc.CartError, match="Only 2 left"):
            cart_svc.update_line(cart, cart.lines[0].line_id, qty=5)

    def test_add_lines_applies_a_proposal_one_at_a_time(self, empty):
        """A proposal built minutes ago must not be trusted about stock."""
        from app.schemas import CartLine

        proposed = [
            CartLine(product_id="P-002", size="L", colour="blue", qty=1,
                     unit_price_pence=1, source="agent"),
            CartLine(product_id="P-001", size="M", colour="black", qty=1,
                     unit_price_pence=1, source="agent"),
        ]
        cart = cart_svc.add_lines(empty, proposed)
        assert len(cart.lines) == 2
        for line in cart.lines:
            assert line.unit_price_pence == catalog.get_product(line.product_id).price_pence
            assert line.unit_price_pence != 1, "the proposal's price was not trusted"


# ===========================================================================
# Before payment
# ===========================================================================


class TestRevalidation:
    def test_recompute_restores_a_tampered_price(self, empty):
        """The last point at which a stale or altered price can be caught."""
        cart = cart_svc.add_line(empty, "P-002", "L", "blue", 2)
        honest_total = cart.total_pence
        tampered = cart.model_copy(update={
            "lines": [cart.lines[0].model_copy(update={"unit_price_pence": 1})]
        })
        assert tampered.total_pence == 2
        assert cart_svc.recompute(tampered).total_pence == honest_total

    def test_recompute_drops_products_that_vanished(self, empty):
        from app.schemas import CartLine

        cart = empty.model_copy(update={
            "lines": [CartLine(product_id="P-999", size="L", colour="blue",
                               qty=1, unit_price_pence=100)]
        })
        assert cart_svc.recompute(cart).is_empty

    def test_healthy_cart_has_no_availability_problems(self, empty):
        cart = cart_svc.add_line(empty, "P-002", "L", "blue", 2)
        assert cart_svc.check_availability(cart) == []

    def test_availability_catches_stock_moving_underneath(self, empty):
        """Stock moves between filling a cart and confirming it."""
        cart = cart_svc.add_line(empty, "P-002", "L", "blue", 1)
        stale = cart.model_copy(update={
            "lines": [cart.lines[0].model_copy(update={"size": "M", "qty": 3})]
        })
        problems = cart_svc.check_availability(stale)
        assert problems and "out of stock in size M" in problems[0]


# ===========================================================================
# Delivery
# ===========================================================================


class TestDelivery:
    def test_options_match_the_policy_text(self):
        """Two sources for one figure is a drift risk. POL-04 and POL-05
        quote these numbers in prose."""
        standard = cart_svc.DELIVERY_OPTIONS["standard"]
        express = cart_svc.DELIVERY_OPTIONS["express"]
        assert standard.fee_pence == 0
        assert express.fee_pence == 499

        pol4 = catalog.get_policy("POL-04").body
        pol5 = catalog.get_policy("POL-05").body
        assert "free of charge" in pol4
        assert "3 to 5 working days" in pol4
        assert "4.99 GBP" in pol5
        assert "next working day" in pol5

    def test_unknown_option_is_refused(self, empty):
        with pytest.raises(cart_svc.CartError, match="Unknown delivery option"):
            cart_svc.set_delivery(empty, "teleport")

    def test_default_is_standard_and_free(self, empty):
        assert empty.delivery.option == "standard"
        assert empty.delivery.fee_pence == 0
