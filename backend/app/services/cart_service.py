"""The cart: every line, every total, every validation.

**Design rule 3** - prices and totals are read from the catalogue by this
module and nowhere else. No agent, prompt or model response is ever the
source of a number that reaches a shopper's total.

**Design rule 4** - never trust client input. Gate 1 lets the shopper change
size, colour and quantity, and that payload arrives from a browser. Every
operation here re-validates against the catalogue, and ``recompute`` re-reads
every unit price from products.json regardless of what the cart claimed.

----------------------------------------------------------------------------
Carts are immutable
----------------------------------------------------------------------------
Every operation returns a new ``Cart``. The graph passes state between nodes
and LangGraph merges those updates; a mutable cart shared across nodes is how
two of them end up disagreeing about what is in it, and the disagreement is
silent.

----------------------------------------------------------------------------
Totals are computed, never stored
----------------------------------------------------------------------------
``subtotal_pence`` and ``total_pence`` are computed properties on the model.
There is no code path that can write a total, which means there is no code
path that can write a *wrong* total. All arithmetic is integer pence.
"""

from __future__ import annotations

from typing import Iterable, Literal

from app.schemas import Cart, CartLine, DeliveryOption, Product, format_pence
from app.services import catalog

#: The delivery options, resolving open question OQ-8.
#:
#: POL-04 and POL-05 quote these numbers in prose. Two sources for one figure
#: is a drift risk, and tests/test_retrieval.py asserts they agree - if you
#: change a fee here, the policy text has to change with it.
DELIVERY_OPTIONS: dict[str, DeliveryOption] = {
    "standard": DeliveryOption(option="standard", fee=0.0, eta_days="3-5 working days"),
    "express": DeliveryOption(option="express", fee=4.99, eta_days="next working day"),
}

#: A cart larger than this is a mistake or an attack, not a shopping trip.
MAX_LINES = 20
MAX_QTY_PER_LINE = 10


class CartError(ValueError):
    """A cart operation that cannot be performed, with a reason a shopper
    can act on.

    ``field`` names what was wrong, so a UI can highlight the right control
    rather than showing a general error.
    """

    def __init__(self, message: str, field: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.field = field


# ===========================================================================
# Validation
# ===========================================================================


def _resolve_product(product_id: str) -> Product:
    try:
        return catalog.get_product(product_id)
    except catalog.UnknownProductError:
        raise CartError(
            f"{product_id} is not a product we sell.", field="product_id"
        ) from None


def validate_selection(
    product_id: str,
    size: str,
    colour: str,
    qty: int,
    *,
    existing_qty: int = 0,
) -> tuple[Product, str, str, int]:
    """Check a selection against the catalogue, returning normalised values.

    This is design rule 4 in one function. Called on every add and every
    edit, including - especially - after a Gate 1 approval, where the values
    have been round-tripped through a browser.

    Args:
        existing_qty: Units of this product/size already in the cart, so the
            stock check considers the combined quantity rather than letting
            two separate adds each pass a check the total would fail.
    """
    product = _resolve_product(product_id)

    if size not in product.sizes:
        raise CartError(
            f"{product.name} does not come in size {size}. "
            f"Available: {', '.join(product.sizes)}.",
            field="size",
        )

    # Colours are not normalised by the schema, so match case-insensitively
    # and return the catalogue's spelling.
    matched = next(
        (c for c in product.colours if c.strip().lower() == colour.strip().lower()),
        None,
    )
    if matched is None:
        raise CartError(
            f"{product.name} does not come in {colour}. "
            f"Available: {', '.join(product.colours)}.",
            field="colour",
        )

    if qty < 1:
        raise CartError("Quantity must be at least 1.", field="qty")
    if qty > MAX_QTY_PER_LINE:
        raise CartError(
            f"We can only sell {MAX_QTY_PER_LINE} of one item at a time.", field="qty"
        )

    available = product.stock_for(size)
    wanted = qty + existing_qty
    if available <= 0:
        raise CartError(
            f"{product.name} is out of stock in size {size}.", field="size"
        )
    if wanted > available:
        already = f" (you already have {existing_qty})" if existing_qty else ""
        raise CartError(
            f"Only {available} left of {product.name} in size {size}{already}.",
            field="qty",
        )

    return product, size, matched, qty


# ===========================================================================
# Operations
# ===========================================================================


def _find(cart: Cart, line_id: str) -> CartLine:
    for line in cart.lines:
        if line.line_id == line_id:
            return line
    raise CartError(f"No cart line {line_id}.", field="line_id")


def _matching_line(cart: Cart, product_id: str, size: str, colour: str) -> CartLine | None:
    for line in cart.lines:
        if (
            line.product_id == product_id
            and line.size == size
            and line.colour.lower() == colour.lower()
        ):
            return line
    return None


def add_line(
    cart: Cart,
    product_id: str,
    size: str,
    colour: str,
    qty: int = 1,
    source: Literal["agent", "shopper"] = "shopper",
) -> Cart:
    """Add a product, or increase the quantity if it is already there.

    Merging is the conventional behaviour and keeps the cart readable.
    ``line_id`` still matters - the REST API addresses lines directly, and
    two lines can differ only by size or colour.
    """
    existing = _matching_line(cart, product_id, size, colour)
    if existing is not None:
        # update_line already accounts for every other line drawing on the
        # same size, so let it do the stock arithmetic.
        return update_line(cart, existing.line_id, qty=existing.qty + qty)

    # Stock is held per size, not per size and colour. Lines in other colours
    # draw on the same units, so they must count towards the check - without
    # this, two units of XL can be sold as "2 blue" plus "1 black".
    already_in_this_size = sum(
        line.qty
        for line in cart.lines
        if line.product_id == product_id and line.size == size
    )
    product, size, colour, qty = validate_selection(
        product_id, size, colour, qty, existing_qty=already_in_this_size
    )

    if len(cart.lines) >= MAX_LINES:
        raise CartError(f"A cart can hold at most {MAX_LINES} lines.", field="lines")

    line = CartLine(
        product_id=product.id,
        size=size,
        colour=colour,
        qty=qty,
        # From the catalogue. Never from a caller, a model or a request body.
        unit_price_pence=product.price_pence,
        source=source,
    )
    return cart.model_copy(update={"lines": [*cart.lines, line]})


def update_line(
    cart: Cart,
    line_id: str,
    *,
    size: str | None = None,
    colour: str | None = None,
    qty: int | None = None,
) -> Cart:
    """Change size, colour or quantity on one line.

    This is the Gate 1 edit path. Every field is re-validated and the price
    is re-read, because the values arrive from a browser and the stock
    position may have changed since the lines were proposed.
    """
    line = _find(cart, line_id)
    new_size = size if size is not None else line.size
    new_colour = colour if colour is not None else line.colour
    new_qty = qty if qty is not None else line.qty

    # Other lines holding the same product and size also consume stock.
    others = sum(
        other.qty
        for other in cart.lines
        if other.line_id != line_id
        and other.product_id == line.product_id
        and other.size == new_size
    )
    product, new_size, new_colour, new_qty = validate_selection(
        line.product_id, new_size, new_colour, new_qty, existing_qty=others
    )

    updated = line.model_copy(
        update={
            "size": new_size,
            "colour": new_colour,
            "qty": new_qty,
            "unit_price_pence": product.price_pence,
        }
    )
    return cart.model_copy(
        update={"lines": [updated if x.line_id == line_id else x for x in cart.lines]}
    )


def remove_line(cart: Cart, line_id: str) -> Cart:
    _find(cart, line_id)
    return cart.model_copy(
        update={"lines": [x for x in cart.lines if x.line_id != line_id]}
    )


def clear(cart: Cart) -> Cart:
    """Empty the cart, keeping the session and delivery choice."""
    return cart.model_copy(update={"lines": []})


def set_delivery(cart: Cart, option: str) -> Cart:
    if option not in DELIVERY_OPTIONS:
        raise CartError(
            f"Unknown delivery option {option!r}. "
            f"Choose from: {', '.join(DELIVERY_OPTIONS)}.",
            field="delivery",
        )
    return cart.model_copy(update={"delivery": DELIVERY_OPTIONS[option]})


def add_lines(cart: Cart, lines: Iterable[CartLine], source: Literal["agent", "shopper"] = "agent") -> Cart:
    """Apply several proposed lines at once. The Gate 1 approval path.

    Applied one at a time through ``add_line`` so each is validated and
    priced from the catalogue - a proposal built minutes ago must not be
    trusted about stock or price now.
    """
    result = cart
    for line in lines:
        result = add_line(
            result, line.product_id, line.size, line.colour, line.qty, source=source
        )
    return result


# ===========================================================================
# Revalidation
# ===========================================================================


def recompute(cart: Cart) -> Cart:
    """Re-read every unit price from the catalogue.

    Totals are computed properties, so refreshing the unit prices refreshes
    everything. Call this after any approval and before any payment: it is
    the last point at which a stale price can be caught.
    """
    refreshed = []
    for line in cart.lines:
        if not catalog.product_exists(line.product_id):
            continue
        refreshed.append(
            line.model_copy(
                update={"unit_price_pence": catalog.get_product(line.product_id).price_pence}
            )
        )
    return cart.model_copy(update={"lines": refreshed})


def check_availability(cart: Cart) -> list[str]:
    """Problems that would stop this cart being bought, in plain words.

    Returns an empty list when the cart is fine. Checked before payment,
    because stock moves between the shopper filling a cart and confirming it.
    """
    problems: list[str] = []
    wanted: dict[tuple[str, str], int] = {}
    for line in cart.lines:
        wanted[(line.product_id, line.size)] = (
            wanted.get((line.product_id, line.size), 0) + line.qty
        )

    for (product_id, size), qty in wanted.items():
        if not catalog.product_exists(product_id):
            problems.append(f"{product_id} is no longer in the catalogue.")
            continue
        product = catalog.get_product(product_id)
        available = product.stock_for(size)
        if available <= 0:
            problems.append(f"{product.name} is out of stock in size {size}.")
        elif qty > available:
            problems.append(
                f"Only {available} left of {product.name} in size {size}, "
                f"but the cart has {qty}."
            )
    return problems


# ===========================================================================
# Display
# ===========================================================================


def summarise(cart: Cart) -> str:
    """One line per item plus totals, for the CLI and the trace."""
    if cart.is_empty:
        return "cart is empty"
    rows = []
    for line in cart.lines:
        name = catalog.get_product(line.product_id).name if catalog.product_exists(line.product_id) else line.product_id
        rows.append(
            f"{line.product_id} {name[:30]} {line.size}/{line.colour} x{line.qty} "
            f"= {format_pence(line.line_total_pence)}"
        )
    rows.append(f"subtotal {format_pence(cart.subtotal_pence)}")
    rows.append(f"delivery {format_pence(cart.delivery.fee_pence)} ({cart.delivery.option})")
    rows.append(f"total {format_pence(cart.total_pence)}")
    return "; ".join(rows)
