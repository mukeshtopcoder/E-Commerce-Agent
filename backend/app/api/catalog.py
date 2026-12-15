"""Catalogue endpoints: browsing without the assistant.

    GET /api/products              list, with filters
    GET /api/products/{id}         one product
    GET /api/products/{id}/market  our price against the sample market
    GET /api/policies              list
    GET /api/policies/{id}         one policy

Read-only. The same ``ProductFilters`` the agents use backs the list, so the
storefront and the assistant cannot disagree about what is in budget or in
stock - which would be a strange thing to explain to a shopper looking at
both.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from app.schemas import Policy, format_pence
from app.services import catalog, price_tool
from app.services.catalog import ProductFilters

router = APIRouter(tags=["catalogue"])


class ProductOut(BaseModel):
    """A product as the storefront shows it.

    ``price`` is a formatted string and ``price_pence`` the integer, so the
    UI never does money arithmetic and never formats it two different ways.
    """

    id: str
    name: str
    brand: str
    category: str
    price: str
    price_pence: int
    description: str
    features: list[str]
    specs: dict
    season: list[str]
    activity: list[str]
    sizes: list[str]
    sizes_in_stock: list[str]
    colours: list[str]
    rating: float
    image: str
    in_stock: bool
    policy_tags: list[str]


def _out(product) -> ProductOut:
    return ProductOut(
        id=product.id,
        name=product.name,
        brand=product.brand,
        category=product.category,
        price=product.price_display,
        price_pence=product.price_pence,
        description=product.description,
        features=product.features,
        specs=product.specs,
        season=product.season,
        activity=product.activity,
        sizes=product.sizes,
        sizes_in_stock=[s for s in product.sizes if product.stock_for(s) > 0],
        colours=product.colours,
        rating=product.rating,
        image=product.image,
        in_stock=product.in_stock,
        policy_tags=product.policy_tags,
    )


@router.get("/products", response_model=list[ProductOut])
def list_products(
    category: str | None = None,
    max_price: float | None = Query(None, gt=0, description="In pounds."),
    feature: list[str] | None = Query(None, description="Required features."),
    season: str | None = None,
    activity: str | None = None,
    in_stock: bool = Query(
        False,
        description=(
            "Hide out-of-stock products. Defaults to showing them: a shop "
            "marks something sold out rather than making it disappear, and a "
            "shopper looking for a product they saw yesterday should find it. "
            "The agent passes in_stock=true, because recommending something "
            "unbuyable is a different mistake."
        ),
    ),
    q: str | None = Query(None, description="Free text over name and description."),
) -> list[ProductOut]:
    filters = ProductFilters(
        max_price_pence=int(round(max_price * 100)) if max_price else None,
        category=category,
        must_have=tuple(feature or ()),
        season=season,
        activity=activity,
        in_stock_only=in_stock,
    )
    found = catalog.filter_products(filters)

    if q:
        # Deliberately a substring match, not the vector index: browsing a
        # shop is not the same task as asking an assistant, and a filter box
        # that returns fuzzy matches is confusing.
        needle = q.strip().lower()
        found = [
            p for p in found
            if needle in p.name.lower() or needle in p.description.lower()
        ]

    return [_out(p) for p in found]


@router.get("/products/{product_id}", response_model=ProductOut)
def get_product(product_id: str) -> ProductOut:
    try:
        return _out(catalog.get_product(product_id))
    except catalog.UnknownProductError:
        raise HTTPException(status_code=404, detail=f"No product {product_id}.") from None


# ===========================================================================
# The market check - what the price bar draws
# ===========================================================================


class MarketQuoteOut(BaseModel):
    """One sampled competitor price.

    Note the two money fields. ``MarketPrice.price_pence`` is a hand-authored
    field that serialises as *pounds*, so handing the raw model to the client
    would ship a pence-named key holding pounds. This model states both forms
    unambiguously instead.
    """

    store: str
    price: str
    price_pence: int
    link: str
    checked_at: str


class MarketCheckOut(BaseModel):
    """Our price against the sample, ready to render without arithmetic.

    Every figure arrives formatted as well as numeric: the bar needs the
    integers to position a marker, and the labels need strings that match
    what the assistant says to the character.

    ``label`` carries the illustrative-sample wording required by design
    rule 6 and must be shown wherever these numbers are.
    """

    product_id: str
    our_price: str
    our_price_pence: int
    quotes: list[MarketQuoteOut] = Field(default_factory=list)
    low: str | None = None
    low_pence: int | None = None
    high: str | None = None
    high_pence: int | None = None
    median: str | None = None
    median_pence: int | None = None
    position: str
    label: str
    sampled_days_ago: int | None = None
    summary: str


@router.get("/products/{product_id}/market", response_model=MarketCheckOut)
def get_market_check(product_id: str) -> MarketCheckOut:
    """404 when the product is unknown, 404 when it has no sampled prices.

    Not every product is covered, and a client asking about one that is not
    should get a plain "no data" rather than an empty bar that implies our
    price sits at the bottom of a range of nothing.
    """
    try:
        catalog.get_product(product_id)
    except catalog.UnknownProductError:
        raise HTTPException(status_code=404, detail=f"No product {product_id}.") from None

    check = price_tool.check_market_price(product_id)
    if check is None or not check.prices:
        raise HTTPException(
            status_code=404, detail=f"No sampled market prices for {product_id}."
        )

    median = price_tool.median_pence(check)
    return MarketCheckOut(
        product_id=check.product_id,
        our_price=format_pence(check.our_price_pence),
        our_price_pence=check.our_price_pence,
        quotes=[
            MarketQuoteOut(
                store=quote.store,
                price=format_pence(quote.price_pence),
                price_pence=quote.price_pence,
                link=str(quote.link),
                checked_at=quote.checked_at.isoformat(),
            )
            for quote in sorted(check.prices, key=lambda q: q.price_pence)
        ],
        low=format_pence(check.min_pence) if check.min_pence is not None else None,
        low_pence=check.min_pence,
        high=format_pence(check.max_pence) if check.max_pence is not None else None,
        high_pence=check.max_pence,
        median=format_pence(median) if median is not None else None,
        median_pence=median,
        position=check.position,
        label=check.label,
        sampled_days_ago=price_tool.age_days(check),
        summary=price_tool.describe(check),
    )


@router.get("/categories", response_model=list[str])
def list_categories() -> list[str]:
    return catalog.categories()


@router.get("/policies", response_model=list[Policy])
def list_policies() -> list[Policy]:
    return list(catalog.all_policies())


@router.get("/policies/{policy_id}", response_model=Policy)
def get_policy(policy_id: str) -> Policy:
    try:
        return catalog.get_policy(policy_id)
    except catalog.UnknownPolicyError:
        raise HTTPException(status_code=404, detail=f"No policy {policy_id}.") from None
