"""Orders: the only thing in this project that outlives the process.

Everything else - carts, mandates, stock decrements, the whole graph - lives
in memory and disappears on restart. An order is a record that something
happened, so it goes to disk.

----------------------------------------------------------------------------
Writing without being able to corrupt the file
----------------------------------------------------------------------------
Appending by rewriting the whole file is fine until the process dies
mid-write, at which point orders.json is a truncated fragment and every
order ever placed is gone. So: serialise to a temporary file in the same
directory, flush it to the physical disk, then rename over the target.

``os.replace`` is atomic on POSIX and on Windows, which is the whole point -
a reader sees either the old file or the new one, never a half-written one.
The temp file must be on the same filesystem for that to hold, hence writing
it beside the target rather than in the system temp directory.

----------------------------------------------------------------------------
The file is gitignored
----------------------------------------------------------------------------
``data/orders.json`` is not in the repository, so a fresh clone has no file
at all. Every read path treats "missing" as "no orders yet" rather than an
error - otherwise the first thing a new checkout does is crash on an empty
order history.
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from pydantic import ValidationError

from app.config import settings
from app.schemas import Approval, Cart, DeliveryOption, Order, Payment

#: Order ids are ORD-YYYYMMDD-NNNN, numbered within the day.
ID_PREFIX = "ORD"


class OrderError(RuntimeError):
    """An order could not be written or read."""


def _path() -> Path:
    return settings.data_path / "orders.json"


# ===========================================================================
# Reading
# ===========================================================================


def load_orders() -> list[Order]:
    """Every order, oldest first. A missing file means none yet.

    Not cached: unlike the catalogue, this changes while the process runs.
    A handful of orders in a POC costs nothing to re-read, and a stale cache
    showing someone their order history without their latest order would be
    a strange thing to debug.
    """
    path = _path()
    if not path.exists():
        return []

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise OrderError(
            f"{path.name} is not valid JSON: {exc}\n"
            "  Orders are written atomically, so this should not happen from "
            "a crash. Something else edited the file."
        ) from exc

    if not isinstance(raw, list):
        raise OrderError(f"{path.name} should contain a list of orders.")

    orders: list[Order] = []
    for index, record in enumerate(raw):
        try:
            orders.append(Order(**record))
        except ValidationError as exc:
            raise OrderError(
                f"Order {index} in {path.name} is malformed: {exc.errors()[0]['msg']}"
            ) from exc
    return orders


def get_order(order_id: str) -> Order:
    for order in load_orders():
        if order.order_id == order_id:
            return order
    raise OrderError(f"No order {order_id}.")


def orders_for_session(session_id: str) -> list[Order]:
    return [o for o in load_orders() if o.session_id == session_id]


def count() -> int:
    return len(load_orders())


# ===========================================================================
# Writing
# ===========================================================================


def next_order_id(existing: Iterable[Order] | None = None) -> str:
    """ORD-20261215-0001, numbered within the day.

    Reading the existing orders to find the next number is fine for one
    shopper on one laptop. It is also exactly the kind of thing that breaks
    under concurrency, which is worth saying out loud rather than discovering
    later: two simultaneous orders would both read the same highest number.
    """
    today = datetime.now(timezone.utc).strftime("%Y%m%d")
    prefix = f"{ID_PREFIX}-{today}-"
    orders = list(existing) if existing is not None else load_orders()

    highest = 0
    for order in orders:
        if order.order_id.startswith(prefix):
            try:
                highest = max(highest, int(order.order_id.rsplit("-", 1)[1]))
            except (IndexError, ValueError):
                continue
    return f"{prefix}{highest + 1:04d}"


def _write_atomically(records: list[dict[str, Any]]) -> None:
    """Replace orders.json in one step, or not at all."""
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)

    # Beside the target, so the rename stays within one filesystem.
    handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=".orders-",
        suffix=".tmp",
        delete=False,
    )
    temp_path = Path(handle.name)
    try:
        with handle:
            json.dump(records, handle, indent=2, default=str)
            handle.flush()
            # Without this the bytes may still be in the OS buffer when the
            # rename lands, which is a corrupt file with extra steps.
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


def save_order(
    session_id: str,
    cart: Cart,
    payment: Payment,
    approvals: dict[str, Approval],
    policies_shown: list[str] | None = None,
    delivery: DeliveryOption | None = None,
) -> Order:
    """Append one order. Only for a captured payment.

    ``approvals`` becomes the audit trail: when each gate was answered. An
    order without both timestamps is a record of something that bypassed a
    gate, so the write refuses rather than quietly storing it.
    """
    if payment.status != "captured":
        raise OrderError(
            f"Refusing to save an order for a {payment.status} payment."
        )
    if cart.is_empty:
        raise OrderError("Refusing to save an order with no lines.")

    gate1 = approvals.get("gate1")
    gate2 = approvals.get("gate2")
    if gate2 is None or getattr(gate2, "decision", None) != "approve":
        raise OrderError(
            "Refusing to save an order without a Gate 2 approval. An order "
            "with no record of consent is worse than no order."
        )

    existing = load_orders()
    order = Order(
        order_id=next_order_id(existing),
        session_id=session_id,
        lines=list(cart.lines),
        delivery=delivery or cart.delivery,
        total_pence=cart.total_pence,
        payment=payment,
        approvals={
            key: value.at
            for key, value in (("gate1_at", gate1), ("gate2_at", gate2))
            if value is not None
        },
        policies_shown=policies_shown or [],
    )

    # by_alias so the delivery fee lands under "fee". Dumped under the
    # field name the key reads "fee_pence" while holding pounds.
    _write_atomically(
        [o.model_dump(mode="json", by_alias=True) for o in [*existing, order]]
    )
    return order


# ===========================================================================
# Testing helpers
# ===========================================================================


def describe(order: Order) -> str:
    from app.schemas import format_pence

    return (
        f"{order.order_id} {len(order.lines)} line(s) "
        f"{format_pence(order.total_pence)} [{order.payment.status}]"
    )
