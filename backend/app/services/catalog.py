"""The catalogue: products and policies, loaded once and served from memory.

**This module is where design rule 3 lives.** Prices, stock and availability are
read from JSON by code here, and every other module that needs them calls into
this one. No agent, prompt or model response is ever the source of a price.

----------------------------------------------------------------------------
Filter first, then rank (decision C3)
----------------------------------------------------------------------------
``filter_products`` applies hard constraints in Python *before* any embedding
is involved. This is not an optimisation - it is a correctness requirement.

"Waterproof jacket under 100 GBP" embeds almost identically to the Hillside
Water-Resistant Softshell at 72.00, which is cheaper and well rated. Pure
vector similarity recommends it. Only a string check on ``features`` excludes
it, and only an integer comparison excludes the 102.00 jacket that happens to
be the best-rated winter shell in the catalogue.

Embeddings rank what is *allowed*. They do not decide what is allowed.

----------------------------------------------------------------------------
Why validation errors are collected rather than raised one at a time
----------------------------------------------------------------------------
``products.json`` is hand-written. Pydantic's default behaviour - raise on the
first bad record - means fixing 40 typos takes 40 restarts. Loading collects
every failure and reports them together, naming each record.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Sequence

from pydantic import ValidationError

from app.config import settings
from app.schemas import Intent, Policy, Product

# ===========================================================================
# Errors
# ===========================================================================


class CatalogueError(RuntimeError):
    """A data file could not be loaded or validated."""


class UnknownProductError(KeyError):
    """A product ID that is not in the catalogue.

    Subclasses KeyError so ordinary dict-style handling still works, while
    letting the API layer map it to a 404 and the grounding checker treat it
    as a hallucinated citation.
    """


class UnknownPolicyError(KeyError):
    """A policy ID that is not in the corpus."""


# ===========================================================================
# Loading
# ===========================================================================


def _read_json(path: Path) -> Any:
    if not path.exists():
        raise CatalogueError(
            f"Data file not found: {path}\n"
            f"  Expected it under DATA_DIR={settings.DATA_DIR!r} "
            f"(resolved to {settings.data_path})."
        )
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise CatalogueError(f"{path.name} is not valid JSON: {exc}") from exc


def _validate_all(records: Iterable[Any], model: type, path: Path) -> list[Any]:
    """Validate every record, reporting all failures at once.

    One restart per typo is a bad way to spend an afternoon.
    """
    good: list[Any] = []
    problems: list[str] = []
    for i, record in enumerate(records):
        try:
            good.append(model(**record))
        except ValidationError as exc:
            rec_id = record.get("id", f"<index {i}>") if isinstance(record, dict) else f"<index {i}>"
            for err in exc.errors():
                loc = ".".join(str(p) for p in err["loc"]) or "(record)"
                problems.append(f"  {rec_id}: {loc} - {err['msg']}")
    if problems:
        raise CatalogueError(
            f"{len(problems)} validation problem(s) in {path.name}:\n" + "\n".join(problems)
        )
    return good


@lru_cache(maxsize=1)
def load_products() -> tuple[Product, ...]:
    """Every product, validated. Cached for the process lifetime."""
    path = settings.data_path / "products.json"
    products = _validate_all(_read_json(path), Product, path)

    ids = [p.id for p in products]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise CatalogueError(f"Duplicate product ids in {path.name}: {sorted(duplicates)}")
    return tuple(products)


@lru_cache(maxsize=1)
def load_policies() -> tuple[Policy, ...]:
    """Every policy, validated. Cached for the process lifetime."""
    path = settings.data_path / "policies.json"
    policies = _validate_all(_read_json(path), Policy, path)

    ids = [p.id for p in policies]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise CatalogueError(f"Duplicate policy ids in {path.name}: {sorted(duplicates)}")
    return tuple(policies)


@lru_cache(maxsize=1)
def _product_index() -> dict[str, Product]:
    return {p.id: p for p in load_products()}


@lru_cache(maxsize=1)
def _policy_index() -> dict[str, Policy]:
    return {p.id: p for p in load_policies()}


def load_catalogue() -> tuple[int, int]:
    """Force-load everything. Call from the FastAPI startup hook.

    Loading eagerly at startup means a malformed catalogue fails while you are
    looking at the terminal, not on the first shopper request.
    """
    products, policies = load_products(), load_policies()
    _product_index(), _policy_index()
    return len(products), len(policies)


def reset_cache() -> None:
    """Drop all cached data. For tests that swap in a fixture catalogue."""
    for fn in (load_products, load_policies, _product_index, _policy_index):
        fn.cache_clear()


# ===========================================================================
# Lookups
# ===========================================================================


def get_product(product_id: str) -> Product:
    """Look up one product. Raises UnknownProductError if it does not exist.

    The grounding checker relies on this raising: a cited ``[P-999]`` that is
    not in the catalogue must fail loudly, not return None and get rendered.
    """
    try:
        return _product_index()[product_id]
    except KeyError:
        raise UnknownProductError(
            f"No product {product_id!r} in the catalogue "
            f"({len(_product_index())} products loaded)"
        ) from None


def get_policy(policy_id: str) -> Policy:
    try:
        return _policy_index()[policy_id]
    except KeyError:
        raise UnknownPolicyError(
            f"No policy {policy_id!r} in the corpus "
            f"({len(_policy_index())} policies loaded)"
        ) from None


def product_exists(product_id: str) -> bool:
    return product_id in _product_index()


def policy_exists(policy_id: str) -> bool:
    return policy_id in _policy_index()


def all_products() -> tuple[Product, ...]:
    return load_products()


def all_policies() -> tuple[Policy, ...]:
    return load_policies()


def categories() -> list[str]:
    return sorted({p.category for p in load_products()})


def stock_for(product_id: str, size: str) -> int:
    """Units available in one size. The only honest answer to 'is it in stock'."""
    return get_product(product_id).stock_for(size)


def decrement_stock(product_id: str, size: str, quantity: int) -> int:
    """Reduce stock after a confirmed order. Returns the units remaining.

    In memory only. ``products.json`` is never rewritten, so a restart
    restores the original stock while ``orders.json`` keeps the orders - the
    two disagree, which is acceptable for a POC and is stated in the README
    rather than quietly tolerated (open question OQ-10).

    Refuses to go negative. If this ever raises, something sold stock it did
    not have, and the right response is a loud failure rather than a
    silently impossible inventory.
    """
    product = get_product(product_id)
    available = product.stock_for(size)
    if quantity < 0:
        raise ValueError("Cannot decrement by a negative quantity.")
    if quantity > available:
        raise CatalogueError(
            f"Cannot take {quantity} of {product_id} in size {size}: "
            f"only {available} remain. Something sold stock it did not have."
        )
    product.stock[size] = available - quantity
    return product.stock[size]


def policies_for_category(category: str) -> list[Policy]:
    """Policies that apply to a category, product-specific ones first.

    Ordering matters: POL-03 (hygiene) must outrank POL-01 (general returns)
    for socks, and the retrieval boost in step 14 uses this ordering.
    """
    matching = [p for p in load_policies() if p.applies_to_category(category)]
    return sorted(matching, key=lambda p: ("all" in p.applies_to, p.id))


# ===========================================================================
# Hard filters
# ===========================================================================

#: Filters that may be dropped when nothing matches, in this order.
#: The budget is deliberately absent - a shopper's stated maximum is never
#: relaxed, because recommending something they said they cannot afford is
#: worse than returning nothing.
SOFT_FILTER_ORDER: tuple[str, ...] = ("activity", "season", "colour")


@dataclass(frozen=True, slots=True)
class ProductFilters:
    """Structured hard constraints, derived from an Intent.

    Frozen so that relaxation produces a new object via ``dataclasses.replace``
    rather than mutating shared state - which keeps "what did we actually
    search for" answerable after the fact.
    """

    max_price_pence: int | None = None
    category: str | None = None
    must_have: tuple[str, ...] = ()
    season: str | None = None
    activity: str | None = None
    size: str | None = None
    colour: str | None = None
    in_stock_only: bool = True

    @classmethod
    def from_intent(cls, intent: Intent) -> "ProductFilters":
        return cls(
            max_price_pence=intent.max_price_pence,
            category=intent.category,
            must_have=tuple(intent.must_have),
            season=intent.season,
            activity=intent.activity,
            size=intent.size,
            colour=intent.colour,
        )

    def relax(self, field: str) -> "ProductFilters":
        """Return a copy with one soft filter dropped."""
        if field not in SOFT_FILTER_ORDER:
            raise ValueError(
                f"{field!r} is not a soft filter. Relaxable: {SOFT_FILTER_ORDER}. "
                "The budget is never relaxed."
            )
        return replace(self, **{field: None})

    def active_soft_filters(self) -> list[str]:
        return [f for f in SOFT_FILTER_ORDER if getattr(self, f) is not None]

    def describe(self) -> str:
        """Human-readable summary, for the trace and for 'what we relaxed'."""
        bits: list[str] = []
        if self.max_price_pence is not None:
            bits.append(f"under £{self.max_price_pence / 100:.2f}")
        if self.category:
            bits.append(self.category)
        if self.must_have:
            bits.append("+".join(self.must_have))
        for f in ("season", "activity", "colour", "size"):
            if (v := getattr(self, f)) is not None:
                bits.append(f"{f}={v}")
        if self.in_stock_only:
            bits.append("in stock")
        return ", ".join(bits) or "no constraints"


def _matches(product: Product, f: ProductFilters) -> bool:
    """Does this product satisfy every hard constraint?

    Deliberately boring. Every check here is one an embedding cannot make.
    """
    if f.max_price_pence is not None and product.price_pence > f.max_price_pence:
        return False

    if f.category is not None and product.category != f.category.strip().lower():
        return False

    # Product.features is lowercased by the schema validator, so a catalogue
    # entry of "Waterproof" still matches a filter of "waterproof".
    if f.must_have and not all(req in product.features for req in f.must_have):
        return False

    if f.season is not None and f.season.strip().lower() not in product.season:
        return False

    if f.activity is not None and f.activity.strip().lower() not in product.activity:
        return False

    # Colours are not normalised by the schema, so compare case-insensitively.
    if f.colour is not None:
        wanted = f.colour.strip().lower()
        if wanted not in {c.strip().lower() for c in product.colours}:
            return False

    if f.size is not None:
        if f.size not in product.sizes:
            return False
        # Asking for a size that exists but has no units is not a match.
        if f.in_stock_only and product.stock_for(f.size) <= 0:
            return False
    elif f.in_stock_only and not product.in_stock:
        return False

    return True


def filter_products(
    filters: ProductFilters,
    candidates: Sequence[Product] | None = None,
) -> list[Product]:
    """Every product satisfying the hard constraints, catalogue order.

    Ranking is not this function's job. It returns the *allowed set*; the
    retriever then orders it by semantic similarity (step 14).
    """
    pool = candidates if candidates is not None else load_products()
    return [p for p in pool if _matches(p, filters)]


def explain_exclusion(product: Product, filters: ProductFilters) -> list[str]:
    """Why a specific product failed the filters.

    Used by the trace panel and by tests. Being able to say "excluded: over
    budget by 2.00" rather than "no results" is most of the difference between
    an assistant that seems to understand and one that seems broken.
    """
    reasons: list[str] = []
    f = filters
    if f.max_price_pence is not None and product.price_pence > f.max_price_pence:
        over = product.price_pence - f.max_price_pence
        reasons.append(f"over budget by £{over / 100:.2f}")
    if f.category is not None and product.category != f.category.strip().lower():
        reasons.append(f"category is {product.category}, not {f.category}")
    for req in f.must_have:
        if req not in product.features:
            reasons.append(f"not {req}")
    if f.season is not None and f.season.strip().lower() not in product.season:
        reasons.append(f"not rated for {f.season}")
    if f.activity is not None and f.activity.strip().lower() not in product.activity:
        reasons.append(f"not intended for {f.activity}")
    if f.colour is not None and f.colour.strip().lower() not in {
        c.strip().lower() for c in product.colours
    }:
        reasons.append(f"not available in {f.colour}")
    if f.size is not None:
        if f.size not in product.sizes:
            reasons.append(f"size {f.size} not made")
        elif f.in_stock_only and product.stock_for(f.size) <= 0:
            reasons.append(f"out of stock in size {f.size}")
    elif f.in_stock_only and not product.in_stock:
        reasons.append("out of stock")
    return reasons
