"""Market prices: our price against a sample of competitors.

Reads ``market_prices.json`` and produces a ``MarketCheck``. Dummy data by
design - the fictional retailers and example.com links are deliberate, since
inventing prices and attributing them to real businesses would be fabricated
competitive data whether or not anyone checked.

----------------------------------------------------------------------------
Design rule 6: honest labelling
----------------------------------------------------------------------------
``MarketCheck.label`` is a schema field with a default, not something a
caller remembers to set, so a comparison cannot reach the UI unlabelled. This
module adds the data's age to that, because "illustrative sample" is more
honest when you can say how old the sample is.

----------------------------------------------------------------------------
On being honest about position
----------------------------------------------------------------------------
Eight of the forty products are priced above their sample range, including
one of the three jackets the demo recommends. That is on purpose. A price
widget that only ever says "we are cheapest" is advertising, and the first
reviewer who notices stops believing the rest of the comparison.
"""

from __future__ import annotations

import json
import statistics
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any

from pydantic import ValidationError

from app.config import settings
from app.schemas import MarketCheck, MarketPrice
from app.services import catalog


class MarketDataError(RuntimeError):
    """The market price file is missing, malformed, or disagrees with the catalogue."""


@lru_cache(maxsize=1)
def load_market_prices() -> dict[str, tuple[MarketPrice, ...]]:
    """Load and validate every competitor price, keyed by product id.

    Also checks referential integrity against the catalogue. The two files
    were written separately and nothing else compares them: a price entry for
    a product that does not exist is dead weight, and more importantly it
    means the two files have drifted and the reverse may also be true.
    """
    path = settings.data_path / "market_prices.json"
    if not path.exists():
        raise MarketDataError(
            f"Market price file not found: {path}\n"
            "  Market comparison is optional - the Comparison agent omits it "
            "when the file is absent - but a missing file is usually a mistake."
        )

    try:
        raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise MarketDataError(f"{path.name} is not valid JSON: {exc}") from exc

    out: dict[str, tuple[MarketPrice, ...]] = {}
    problems: list[str] = []

    for product_id, entries in raw.items():
        if not catalog.product_exists(product_id):
            problems.append(f"  {product_id}: no such product in the catalogue")
            continue
        try:
            out[product_id] = tuple(MarketPrice(**entry) for entry in entries)
        except ValidationError as exc:
            for err in exc.errors():
                loc = ".".join(str(p) for p in err["loc"]) or "(record)"
                problems.append(f"  {product_id}: {loc} - {err['msg']}")

    if problems:
        raise MarketDataError(
            f"{len(problems)} problem(s) in {path.name}:\n" + "\n".join(problems)
        )
    return out


def reset_cache() -> None:
    """Drop the cached prices. For tests using fixture data."""
    load_market_prices.cache_clear()


# ===========================================================================
# The tool
# ===========================================================================


def check_market_price(product_id: str) -> MarketCheck | None:
    """Compare our price with the sample.

    Returns ``None`` when there is no data for this product, rather than an
    empty MarketCheck: a comparison with nothing in it is not a finding, and
    the caller should omit the whole section rather than render an empty one.
    """
    prices = load_market_prices().get(product_id)
    if not prices:
        return None

    ours = catalog.get_product(product_id).price_pence
    lowest = min(p.price_pence for p in prices)
    highest = max(p.price_pence for p in prices)

    if ours < lowest:
        position = "below"
    elif ours > highest:
        position = "above"
    else:
        position = "within"

    return MarketCheck(
        product_id=product_id,
        our_price_pence=ours,
        prices=list(prices),
        position=position,
    )


def median_pence(check: MarketCheck) -> int | None:
    """Middle competitor price. More representative than the mean on three
    samples, where one outlier moves the mean a long way."""
    if not check.prices:
        return None
    return int(statistics.median(p.price_pence for p in check.prices))


def difference_pence(check: MarketCheck) -> int:
    """How far our price sits outside the range. Zero when within it.

    Signed: negative means cheaper than the cheapest competitor, positive
    means dearer than the dearest.
    """
    if check.position == "below":
        return check.our_price_pence - (check.min_pence or check.our_price_pence)
    if check.position == "above":
        return check.our_price_pence - (check.max_pence or check.our_price_pence)
    return 0


def age_days(check: MarketCheck) -> int | None:
    """How stale the sample is, from the most recent check."""
    if not check.prices:
        return None
    newest = max(p.checked_at for p in check.prices)
    if newest.tzinfo is None:
        newest = newest.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - newest).days


def describe(check: MarketCheck) -> str:
    """One line for the findings block and the trace.

    Deliberately contains no catalogue price. Our price reaches the shopper
    as a {{price:P-xxx}} placeholder; stating it here would hand the model a
    figure it could then write out in prose, which is the rule the
    placeholder exists to enforce.
    """
    from app.schemas import format_pence

    if not check.prices:
        return f"{check.product_id}: no market data"

    low = format_pence(check.min_pence or 0)
    high = format_pence(check.max_pence or 0)
    age = age_days(check)
    freshness = f", sampled {age} days ago" if age is not None else ""
    return (
        f"{check.product_id} sits {check.position} a sample range of "
        f"{low} to {high} across {len(check.prices)} retailers"
        f"{freshness} - {check.label}"
    )


def coverage() -> dict[str, Any]:
    """How much of the catalogue has price data. For /api/health and tests."""
    prices = load_market_prices()
    products = catalog.all_products()
    positions: dict[str, int] = {"below": 0, "within": 0, "above": 0}
    for product in products:
        check = check_market_price(product.id)
        if check is not None:
            positions[check.position] += 1
    return {
        "products_with_data": len(prices),
        "products_total": len(products),
        "entries": sum(len(v) for v in prices.values()),
        "positions": positions,
        "retailers": sorted({p.store for v in prices.values() for p in v}),
    }
