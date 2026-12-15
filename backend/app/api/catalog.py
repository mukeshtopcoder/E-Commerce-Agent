"""Catalogue endpoints: browsing without the assistant.

    GET /api/products          list, with filters
    GET /api/products/{id}     one product
    GET /api/policies          list
    GET /api/policies/{id}     one policy

Read-only. The same ``ProductFilters`` the agents use backs the list, so the
storefront and the assistant cannot disagree about what is in budget or in
stock - which would be a strange thing to explain to a shopper looking at
both.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from app.schemas import Policy, format_pence
from app.services import catalog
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
