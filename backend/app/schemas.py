"""Pydantic models - the spine of the project.

These objects do three jobs at once, which is why they live in one file and
why the shapes are worth getting right before anything else is built:

1. **Data validation.** ``products.json`` and ``policies.json`` are written by
   hand. ``extra="forbid"`` and the ID patterns turn a typo into a startup
   error naming the bad record, rather than a field that silently reads as
   ``None`` three layers away.
2. **Agent structured output.** ``Intent``, ``Route`` and ``Comparison`` are
   what the model is asked to produce. Their field names and descriptions are
   effectively part of the prompt.
3. **API contract.** The same models serialize to the frontend.

----------------------------------------------------------------------------
Money
----------------------------------------------------------------------------
**Integer pence internally, pounds on the wire.**

Floats cannot represent 89.99, so ``89.99 * 3`` is ``269.96999999999997``.
That is not a rounding nuisance - it silently fails the
``cart.total <= intent.max_amount`` check that Gate 2 depends on, and the
cause is invisible in the logs.

Which direction a model converts depends on who writes the file:

* **Hand-authored input** - products.json, policies.json, market_prices.json,
  and DeliveryOption - holds decimal pounds, because a person edits it. These
  fields use ``Pence``, converting on the way in and back on the way out.
* **Machine-written records** - cart lines, purchase intents, orders - hold
  integer pence, with a ``*_display`` field alongside so the file still reads
  as money. These do not convert.

The split exists because one field cannot do both. A field that turns a
number into pence cannot tell ``89.99`` (pounds from a file) from ``8999``
(pence from code), and would quietly make the second one 899900. Orders
round-trip through disk, so this is not hypothetical - writing pounds and
reading them back as an int is what broke the first time an order was
re-read.

----------------------------------------------------------------------------
Units by audience
----------------------------------------------------------------------------
* **Model-facing** fields use natural units - ``Intent.max_price`` is
  ``100.0`` because the prompt reads "maximum price in GBP" and the model
  should answer in the units a shopper used.
* **Internal** fields use pence - ``CartLine.unit_price_pence`` is computed
  by code from the catalogue and is never asked of a model (design rule 3).
"""

from __future__ import annotations

import uuid
from datetime import date, datetime, timezone
from decimal import Decimal
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    computed_field,
    field_serializer,
    field_validator,
    model_validator,
)

# ===========================================================================
# Money helpers
# ===========================================================================


def _pounds_to_pence(value: Any) -> Any:
    """Convert decimal pounds from JSON into integer pence.

    The wire format is always pounds: ``89.99`` and ``90`` both mean pounds,
    never pence. Decimal(str(...)) avoids binary float error - Decimal("89.99")
    is exact where float 89.99 is not.
    """
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        # Plain integer in JSON means whole pounds: 90 -> 9000p
        return value * 100
    if isinstance(value, (float, str, Decimal)):
        return int((Decimal(str(value)) * 100).to_integral_value(rounding="ROUND_HALF_UP"))
    return value


def _pence_to_pounds(pence: int) -> float:
    """Convert back for JSON output, so files stay human-readable."""
    return float(Decimal(pence) / 100)


def format_pence(pence: int, currency: str = "GBP") -> str:
    """Render money for display. The only place money becomes a string.

    The grounding checker substitutes ``{{price:P-xxx}}`` placeholders using
    this, so the model never writes a price in its own words.
    """
    symbol = {"GBP": "£", "EUR": "€", "USD": "$"}.get(currency, "")
    return f"{symbol}{Decimal(pence) / 100:.2f}"


#: An integer-pence field that accepts decimal pounds on input.
Pence = Annotated[int, BeforeValidator(_pounds_to_pence)]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


# ===========================================================================
# Catalogue - validates the hand-written JSON data files
# ===========================================================================


class StrictModel(BaseModel):
    """Base for records loaded from hand-authored JSON.

    ``extra="forbid"`` is the point: writing ``"colors"`` instead of
    ``"colours"`` in one of 40 product records should fail loudly at startup,
    not read as an empty list and quietly break a filter.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class Product(StrictModel):
    """One catalogue item. Source of truth for price and stock (design rule 3)."""

    id: str = Field(pattern=r"^P-\d{3}$", description="e.g. P-012")
    name: str = Field(min_length=3)
    brand: str
    category: str
    # JSON key is "price" in pounds; attribute is price_pence in integer pence.
    price_pence: Pence = Field(alias="price", gt=0)
    currency: Literal["GBP"] = "GBP"
    description: str = Field(min_length=10)
    features: list[str] = Field(default_factory=list)
    specs: dict[str, Any] = Field(default_factory=dict)
    season: list[str] = Field(default_factory=list)
    activity: list[str] = Field(default_factory=list)
    sizes: list[str] = Field(min_length=1)
    colours: list[str] = Field(min_length=1)
    stock: dict[str, int] = Field(description="size -> units available")
    rating: float = Field(ge=0, le=5)
    image: str
    policy_tags: list[str] = Field(default_factory=list)

    @field_serializer("price_pence")
    def _ser_price(self, v: int) -> float:
        return _pence_to_pounds(v)

    @field_validator("features", "season", "activity", mode="after")
    @classmethod
    def _lowercase_tags(cls, v: list[str]) -> list[str]:
        """Filters compare against these, so normalise once here.

        Otherwise "Waterproof" in the data silently fails a `waterproof`
        filter and the product vanishes from results for no visible reason.
        """
        return [item.strip().lower() for item in v]

    @model_validator(mode="after")
    def _stock_keys_match_sizes(self) -> "Product":
        """Every stock key must be a declared size, and every size needs stock.

        A real mistake this catches: declaring sizes S/M/L/XL but giving stock
        for only S/M/L. The missing size is then orderable with no stock
        record, and the payment-time stock check fails with a KeyError.
        """
        missing = set(self.sizes) - set(self.stock)
        unknown = set(self.stock) - set(self.sizes)
        if missing or unknown:
            problems = []
            if missing:
                problems.append(f"sizes with no stock entry: {sorted(missing)}")
            if unknown:
                problems.append(f"stock entries for undeclared sizes: {sorted(unknown)}")
            raise ValueError(f"{self.id}: " + "; ".join(problems))
        return self

    # --- convenience used by filters and the cart -------------------------

    def stock_for(self, size: str) -> int:
        return self.stock.get(size, 0)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def in_stock(self) -> bool:
        """True if any size has units. The `in_stock` hard filter uses this."""
        return any(units > 0 for units in self.stock.values())

    @property
    def price_display(self) -> str:
        return format_pence(self.price_pence, self.currency)


class Policy(StrictModel):
    """One store policy. Cited as [POL-xx] in answers."""

    id: str = Field(pattern=r"^POL-\d{2}$", description="e.g. POL-01")
    title: str
    category: str
    applies_to: list[str] = Field(
        default_factory=lambda: ["all"],
        description="Product categories, or ['all']. Boosts policy retrieval.",
    )
    body: str = Field(min_length=20)
    effective_date: date

    @field_validator("applies_to", mode="after")
    @classmethod
    def _lowercase(cls, v: list[str]) -> list[str]:
        return [item.strip().lower() for item in v]

    def applies_to_category(self, category: str) -> bool:
        return "all" in self.applies_to or category.lower() in self.applies_to


class MarketPrice(StrictModel):
    """One competitor price. Dummy data - never presented as live."""

    store: str
    price_pence: Pence = Field(alias="price", gt=0)
    link: str
    checked_at: datetime

    @field_serializer("price_pence")
    def _ser_price(self, v: int) -> float:
        return _pence_to_pounds(v)


# ===========================================================================
# Agent layer - structured output the model produces
# ===========================================================================


class Route(StrEnum):
    """How the orchestrator classifies each turn. One route per turn."""

    FIND_AND_RECOMMEND = "find_and_recommend"
    REFINE = "refine"
    POLICY_QUESTION = "policy_question"
    PRODUCT_QUESTION = "product_question"
    CART_ACTION = "cart_action"
    CHECKOUT = "checkout"
    OUT_OF_SCOPE = "out_of_scope"


class Intent(BaseModel):
    """The shopping goal as a typed object.

    Model-facing: these field names and descriptions are read by the model,
    so they use shopper vocabulary and natural units (pounds, not pence).

    Also doubles as the basis for the payment purchase intent - ``max_price``
    becomes the spending ceiling the mock merchant enforces.
    """

    model_config = ConfigDict(extra="forbid")

    item_type: str | None = Field(None, description="e.g. 'jacket', 'boots'")
    category: str | None = Field(None, description="Catalogue category if known")
    max_price: float | None = Field(
        None, gt=0, description="Maximum price in GBP, e.g. 100.0. A hard limit."
    )
    currency: Literal["GBP"] = "GBP"
    must_have: list[str] = Field(
        default_factory=list,
        description="Required features, e.g. ['waterproof']. Hard filters.",
    )
    season: str | None = Field(None, description="e.g. 'winter'. Soft filter.")
    activity: str | None = Field(None, description="e.g. 'hiking'. Soft filter.")
    size: str | None = None
    colour: str | None = None
    quantity: int = Field(1, ge=1, le=10)

    @field_validator("must_have", mode="after")
    @classmethod
    def _lowercase(cls, v: list[str]) -> list[str]:
        return [item.strip().lower() for item in v]

    @property
    def max_price_pence(self) -> int | None:
        """The budget as integer pence, for comparison against prices."""
        if self.max_price is None:
            return None
        return _pounds_to_pence(self.max_price)


class OrchestratorDecision(BaseModel):
    """The orchestrator's single structured output: where to go, and why.

    Route and intent are produced in one call rather than two. They are not
    independent - "something cheaper" is only a ``refine`` because of what
    the intent carries over from the previous turn - and splitting them would
    mean two model calls that can disagree with each other.
    """

    model_config = ConfigDict(extra="forbid")

    route: Route = Field(description="Exactly one route for this turn.")
    intent: Intent = Field(
        description=(
            "The shopping goal as structured fields. For a refine turn, the "
            "previous intent with the requested change applied. For a turn "
            "with no product context, an empty Intent."
        )
    )
    reasoning: str = Field(
        default="",
        max_length=200,
        description="One short sentence on why this route. Shown in the trace.",
    )
    #: Product IDs the user referred to, if any - "is P-007 breathable?" or
    #: "add the second one". Resolved to real ids by the node, not invented here.
    referenced_product_ids: list[str] = Field(default_factory=list)


class RetrievedProduct(BaseModel):
    """A product that survived filtering, with its retrieval score.

    ``source_text`` is what went into the prompt. The grounding checker uses
    the set of retrieved IDs to decide whether a citation is legitimate.
    """

    product_id: str
    score: float
    source_text: str


class RetrievedPolicy(BaseModel):
    policy_id: str
    score: float
    source_text: str


class RelaxationNote(BaseModel):
    """Records which soft filter was dropped when nothing matched.

    The answer must say so - silently widening a search and presenting the
    results as matches is a quiet form of lying.
    """

    dropped: list[str] = Field(default_factory=list)
    reason: str = ""


class NearMiss(BaseModel):
    """A product that failed exactly one hard constraint.

    Worth carrying through the graph: "excluded only because it is 2.00 over
    budget" is useful to a shopper, and lets a dead-end search still say
    something true instead of "no results". A product that failed four
    constraints is simply irrelevant and is not recorded.
    """

    product_id: str
    reason: str


class MarketCheck(BaseModel):
    """Our price against dummy competitor prices.

    ``label`` is not decoration - design rule 6 requires the sample data to
    be marked as illustrative wherever it is shown.
    """

    product_id: str
    our_price_pence: int
    prices: list[MarketPrice] = Field(default_factory=list)
    position: Literal["below", "within", "above", "unknown"] = "unknown"
    label: str = "Illustrative sample, not live data"

    @property
    def min_pence(self) -> int | None:
        return min((p.price_pence for p in self.prices), default=None)

    @property
    def max_pence(self) -> int | None:
        return max((p.price_pence for p in self.prices), default=None)


class ComparisonItem(BaseModel):
    """One of the top three, with the model's trade-off reasoning."""

    product_id: str
    rank: int = Field(ge=1, le=3)
    strengths: list[str] = Field(default_factory=list)
    trade_offs: list[str] = Field(default_factory=list)


class Comparison(BaseModel):
    """Model-facing structured output from the Comparison agent."""

    model_config = ConfigDict(extra="forbid")

    items: list[ComparisonItem] = Field(max_length=3)
    summary: str = Field(description="One or two sentences. Cite IDs as [P-xxx].")


class PolicyAnswer(BaseModel):
    """An answer grounded in retrieved policy text."""

    question: str
    answer: str
    policy_ids: list[str] = Field(default_factory=list)


class Source(BaseModel):
    """One citation chip under an answer.

    The UI renders these as clickable chips that open the product or policy.
    Every source here was genuinely retrieved and genuinely cited - that is
    what makes the chip an audit trail rather than decoration.
    """

    id: str
    kind: Literal["product", "policy"]
    title: str
    snippet: str = Field(description="First line or so, for the chip tooltip.")


class Recommendation(BaseModel):
    """The assembled, validated answer that reaches the user.

    ``sources`` is what the UI renders as clickable chips, and what the
    grounding checker validated the citations against.
    """

    text: str
    product_ids: list[str] = Field(default_factory=list)
    policy_ids: list[str] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)
    relaxation: RelaxationNote | None = None
    #: True when grounding could not produce a valid answer and the safe
    #: fallback text was used instead. The UI shows this differently.
    fallback_used: bool = False


# ===========================================================================
# Cart, payment, order - never model-facing, always computed by code
# ===========================================================================


def _new_line_id() -> str:
    return uuid.uuid4().hex[:8]


class CartLine(BaseModel):
    """One line in the cart.

    ``line_id`` resolves open question OQ-7: the API addresses
    ``/cart/items/{line_id}``, but no documented cart shape had an id. It is
    needed because the same product in the same size and colour can appear
    twice (a gift and one for yourself), so product_id is not a key.

    ``source`` records who added it - the agent or the shopper. The design
    doc put this on the cart; it belongs per line, since one cart can mix
    both (open question OQ-6).
    """

    line_id: str = Field(default_factory=_new_line_id)
    product_id: str = Field(pattern=r"^P-\d{3}$")
    size: str
    colour: str
    qty: int = Field(ge=1, le=10)
    # Always re-read from the catalogue, never carried over from a model or
    # trusted from the client (design rules 3 and 4).
    unit_price_pence: int = Field(gt=0)
    source: Literal["agent", "shopper"] = "shopper"

    @property
    def line_total_pence(self) -> int:
        return self.unit_price_pence * self.qty

    @computed_field  # type: ignore[prop-decorator]
    @property
    def line_total_display(self) -> str:
        """Readable money for the wire. The integer stays the source of truth."""
        return format_pence(self.line_total_pence)

class DeliveryOption(BaseModel):
    """Delivery choice and fee.

    ``populate_by_name`` is not decoration. The fee field is named
    ``fee_pence`` and aliased ``fee``, so it serialises under the field name
    and - without this - could only be *read* under the alias. An order with
    express delivery round-tripped through disk as free delivery, silently
    falling back to the default, because nothing rejected the unknown key.
    The hand-authored models inherit this from StrictModel; this one did not.

    The fee crosses the wire as **pounds under the key** ``fee``, like every
    other hand-authored money field, which is why orders are written with
    ``by_alias=True``: dumped under the field name the key would read
    ``fee_pence`` while still holding pounds, and a reader who trusted that
    name would be wrong by a factor of a hundred. ``fee_display`` is there so
    no caller has to format money itself; ``format_pence`` is the only place
    money becomes a string.

    Neither design document defined these, but Gate 2 shows a fee and a total,
    so the numbers have to come from somewhere defensible (open question OQ-8).
    The policy wording in POL-04 and POL-05 must mirror whatever is set here.
    """

    model_config = ConfigDict(populate_by_name=True)

    option: Literal["standard", "express"] = "standard"
    fee_pence: Pence = Field(alias="fee", default=0)
    eta_days: str = "3-5 working days"

    @field_serializer("fee_pence")
    def _ser_fee(self, v: int) -> float:
        return _pence_to_pounds(v)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def fee_display(self) -> str:
        return format_pence(self.fee_pence)


class Cart(BaseModel):
    """Session cart. Totals are always recomputed, never stored and trusted."""

    session_id: str
    lines: list[CartLine] = Field(default_factory=list)
    delivery: DeliveryOption = Field(default_factory=DeliveryOption)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def subtotal_pence(self) -> int:
        return sum(line.line_total_pence for line in self.lines)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_pence(self) -> int:
        return self.subtotal_pence + self.delivery.fee_pence

    @property
    def is_empty(self) -> bool:
        return not self.lines


class EnrolledCard(BaseModel):
    """A tokenised demo card. Design rule 5: no real card data exists.

    There is deliberately no field for a card number. Not "we don't populate
    it" - the model cannot hold one, so no amount of careless code can put a
    PAN into graph state, a checkpoint, a log line or an order record.

    What the agent sees is ``token_ref``. What the shopper sees is
    ``masked``. Neither is a card.
    """

    token_ref: str = Field(description="e.g. tok_mock_a1b2c3d4e5f6")
    brand: Literal["Visa", "Mastercard", "American Express"] = "Visa"
    last4: str = Field(pattern=r"^\d{4}$")
    expiry: str = Field(pattern=r"^\d{2}/\d{2}$", description="MM/YY")
    cardholder: str = "Demo Customer"

    @property
    def masked(self) -> str:
        """What the checkout page shows. Never more than this."""
        return f"{self.brand} •••• {self.last4}"


class PurchaseIntent(BaseModel):
    """The spending mandate created at Gate 1 and spent at Gate 2.

    ``max_amount_pence`` is the ceiling the mock merchant enforces before
    payment. If the cart later exceeds it - because quantity went up at a
    Gate 1 edit - checkout must not pay; it asks for a new approval, which
    creates a new intent.
    """

    intent_id: str = Field(default_factory=lambda: f"pi_mock_{uuid.uuid4().hex[:12]}")
    session_id: str
    items: list[CartLine] = Field(default_factory=list)
    max_amount_pence: int = Field(gt=0)
    currency: Literal["GBP"] = "GBP"
    constraints: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=_utcnow)
    expires_at: datetime | None = None
    status: Literal["open", "cancelled", "closed"] = "open"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def max_amount_display(self) -> str:
        return format_pence(self.max_amount_pence)

class Approval(BaseModel):
    """A recorded human decision at a gate.

    ``payment_sim.get_token()`` refuses unless the Gate 2 approval is present
    in graph state. This object is that proof (design rule 1).
    """

    gate: Literal[1, 2]
    decision: Literal["approve", "reject", "edit"]
    at: datetime = Field(default_factory=_utcnow)
    edits: dict[str, Any] | None = None


class Payment(BaseModel):
    """Result of the simulated payment. No real money, ever."""

    intent_id: str
    token_ref: str = Field(description="Masked token, e.g. tok_mock_...4242")
    status: Literal["captured", "declined", "error"]
    simulated: Literal[True] = True
    message: str | None = None


class OrderSummary(BaseModel):
    """What Gate 2 shows before asking for confirmation."""

    lines: list[CartLine]
    delivery: DeliveryOption
    subtotal_pence: int
    total_pence: int
    policy_ids: list[str] = Field(default_factory=list)
    within_intent_limit: bool = True

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_display(self) -> str:
        return format_pence(self.total_pence)

class Order(BaseModel):
    """A completed mock order, appended to orders.json."""

    order_id: str
    created_at: datetime = Field(default_factory=_utcnow)
    session_id: str
    lines: list[CartLine]
    delivery: DeliveryOption
    total_pence: int = Field(gt=0)
    payment: Payment
    approvals: dict[str, datetime] = Field(
        default_factory=dict, description="gate1_at / gate2_at - the audit trail"
    )
    policies_shown: list[str] = Field(default_factory=list)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_display(self) -> str:
        """So orders.json reads as money to a person opening it, while the
        integer it round-trips on stays exact."""
        return format_pence(self.total_pence)



# ===========================================================================
# Trace - what the UI renders as the live agent timeline
# ===========================================================================


class TraceEvent(BaseModel):
    """One row in the agent trace panel.

    The trace is the only thing that makes six agents visible rather than a
    black box, so every node appends to it.
    """

    agent: str
    step: str
    status: Literal["running", "done", "error"] = "running"
    detail: str | None = None
    tool: str | None = None
    duration_ms: int | None = None
    at: datetime = Field(default_factory=_utcnow)
