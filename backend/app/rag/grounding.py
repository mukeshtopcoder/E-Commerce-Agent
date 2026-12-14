"""Design rule 2, in code: grounded answers only.

A prompt *asks* a model to cite correctly and to never state a price from
memory. This module *checks*. The difference matters, because a model that
ignores an instruction still must not be able to invent a product, quote a
wrong price, or recommend something the shopper cannot buy.

----------------------------------------------------------------------------
What it does, in order
----------------------------------------------------------------------------
1. **Citations.** Every [P-xxx] and [POL-xx] in the answer must have been in
   the retrieved set. A citation of something never retrieved is a
   hallucination even if the id happens to exist in the catalogue - the model
   was not shown it, so it cannot be reporting what it read.

2. **Prices.** ``{{price:P-xxx}}`` placeholders are filled from the
   catalogue. A literal currency figure in an answer that cites products is a
   violation: the model has written a number in its own words.

3. **Constraints.** A cited product is re-checked against the hard filters.
   This is what catches a recommendation of the 102.00 jacket when the
   shopper said under 100.

4. **Sources.** The validated ids become the chips under the answer.

Then: one retry with the specific problems named, and a safe fallback if that
also fails. Bounded at one, deliberately - an unbounded retry on a prompt the
model cannot satisfy burns tokens silently and spins forever on the stub.

----------------------------------------------------------------------------
Where literal prices are allowed
----------------------------------------------------------------------------
A policy answer quoting "4.99 GBP" from POL-05 is grounded - it is reading
the figure out of the source it cites. A product answer writing "89.99" is
not; that number must come from the catalogue via a placeholder.

So the literal-price check applies only when products are cited. The global
contract says "never state a price in your own words"; the useful reading is
"never state a *product's* price".
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Sequence

from app.schemas import (
    Policy,
    Product,
    RelaxationNote,
    RetrievedPolicy,
    RetrievedProduct,
    Recommendation,
    Source,
    format_pence,
)
from app.services import catalog
from app.services.catalog import ProductFilters

PRODUCT_CITATION = re.compile(r"\[(P-\d{3})\]")
POLICY_CITATION = re.compile(r"\[(POL-\d{2})\]")
PRICE_PLACEHOLDER = re.compile(r"\{\{price:(P-\d{3})\}\}")
#: A currency figure written out: "£89.99", "89.99 GBP", "GBP 89.99".
#: A currency figure written out. The digit groups deliberately cannot end in
#: a comma, or "£99, though" captures as "£99,".
LITERAL_PRICE = re.compile(
    r"(?:£\s?\d{1,3}(?:,\d{3})*(?:\.\d{2})?)|(?:\b\d{1,3}(?:,\d{3})*\.\d{2}\s?GBP\b)"
)
#: Any leftover placeholder, including ones we do not know how to fill.
ANY_PLACEHOLDER = re.compile(r"\{\{[^}]+\}\}")

DEFAULT_FALLBACK = (
    "I'm not able to give you a reliable answer on that right now. "
    "Please try rephrasing, or contact customer service."
)


# ===========================================================================
# Violations
# ===========================================================================


@dataclass(frozen=True, slots=True)
class Violation:
    """One thing wrong with a generated answer."""

    kind: str
    detail: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.detail}"


@dataclass(slots=True)
class GroundingResult:
    """A validated answer, or the reason it could not be validated."""

    text: str
    ok: bool = True
    product_ids: list[str] = field(default_factory=list)
    policy_ids: list[str] = field(default_factory=list)
    sources: list[Source] = field(default_factory=list)
    violations: list[Violation] = field(default_factory=list)
    fallback_used: bool = False
    attempts: int = 1

    def as_recommendation(self, relaxation: RelaxationNote | None = None) -> Recommendation:
        return Recommendation(
            text=self.text,
            product_ids=self.product_ids,
            policy_ids=self.policy_ids,
            sources=self.sources,
            relaxation=relaxation,
            fallback_used=self.fallback_used,
        )


# ===========================================================================
# Source blocks
# ===========================================================================


def format_sources(
    products: Sequence[RetrievedProduct] = (),
    policies: Sequence[RetrievedPolicy] = (),
) -> str:
    """Build the tagged <sources> block that goes into a prompt.

    The tags mark a boundary: everything inside is reference material the
    model may read and cite, and nothing inside is an instruction it may
    follow. In a real deployment a product description is attacker-controlled
    text, and this is the structural half of not treating it as a command -
    the prompts state the other half.

    Moved here from nodes/policy.py: this module owns the grounding contract,
    and products and policies need identical treatment.
    """
    blocks: list[str] = []
    for item in products:
        blocks.append(f'  <product id="{item.product_id}">{item.source_text}</product>')
    for item in policies:
        blocks.append(f'  <policy id="{item.policy_id}">{item.source_text}</policy>')
    if not blocks:
        return "<sources>\n</sources>"
    return "<sources>\n" + "\n".join(blocks) + "\n</sources>"


def build_sources(product_ids: Sequence[str], policy_ids: Sequence[str]) -> list[Source]:
    """Turn validated ids into UI chips."""
    sources: list[Source] = []
    for pid in product_ids:
        if not catalog.product_exists(pid):
            continue
        product: Product = catalog.get_product(pid)
        sources.append(
            Source(
                id=pid,
                kind="product",
                title=product.name,
                snippet=f"{product.brand} - {product.price_display}",
            )
        )
    for pol_id in policy_ids:
        if not catalog.policy_exists(pol_id):
            continue
        policy: Policy = catalog.get_policy(pol_id)
        first_sentence = policy.body.split(". ")[0]
        sources.append(
            Source(
                id=pol_id,
                kind="policy",
                title=policy.title,
                snippet=first_sentence[:160] + ("..." if len(first_sentence) > 160 else ""),
            )
        )
    return sources


# ===========================================================================
# The individual checks
# ===========================================================================


def extract_citations(text: str) -> tuple[list[str], list[str]]:
    """Cited product and policy ids, in order of first appearance."""
    products = list(dict.fromkeys(PRODUCT_CITATION.findall(text)))
    policies = list(dict.fromkeys(POLICY_CITATION.findall(text)))
    return products, policies


def substitute_prices(text: str) -> tuple[str, list[Violation]]:
    """Fill ``{{price:P-xxx}}`` from the catalogue.

    The price reaching the shopper comes from products.json through this
    function, never from the model's output. That is the whole point of the
    placeholder: the model marks *where* a price goes and the server decides
    *what* it is.
    """
    violations: list[Violation] = []

    def _fill(match: re.Match[str]) -> str:
        product_id = match.group(1)
        if not catalog.product_exists(product_id):
            violations.append(
                Violation(
                    "unknown_price_placeholder",
                    f"{{{{price:{product_id}}}}} refers to a product that does not exist",
                )
            )
            return "(price unavailable)"
        return catalog.get_product(product_id).price_display

    filled = PRICE_PLACEHOLDER.sub(_fill, text)

    for leftover in ANY_PLACEHOLDER.findall(filled):
        violations.append(
            Violation("unresolved_placeholder", f"{leftover} was left in the answer")
        )
    return filled, violations


def check_citations(
    cited_products: Sequence[str],
    cited_policies: Sequence[str],
    allowed_products: Sequence[str],
    allowed_policies: Sequence[str],
) -> list[Violation]:
    """Reject citations of things that were never retrieved."""
    violations: list[Violation] = []
    allowed_p, allowed_pol = set(allowed_products), set(allowed_policies)

    for pid in cited_products:
        if pid in allowed_p:
            continue
        if catalog.product_exists(pid):
            # Real product, but not one we showed the model. It is reporting
            # something it was not given, which is a hallucination that
            # happens to be about a real item.
            violations.append(
                Violation(
                    "uncited_product",
                    f"[{pid}] exists but was not among the retrieved products",
                )
            )
        else:
            violations.append(
                Violation("invented_product", f"[{pid}] is not a real product")
            )

    for pol_id in cited_policies:
        if pol_id in allowed_pol:
            continue
        if catalog.policy_exists(pol_id):
            violations.append(
                Violation(
                    "uncited_policy",
                    f"[{pol_id}] exists but was not among the retrieved policies",
                )
            )
        else:
            violations.append(
                Violation("invented_policy", f"[{pol_id}] is not a real policy")
            )
    return violations


def check_constraints(
    cited_products: Sequence[str], filters: ProductFilters | None
) -> list[Violation]:
    """Re-check every recommended product against the hard constraints.

    Retrieval already filtered, so this should never fire - which is exactly
    why it is here. It catches the case where a model recommends a product it
    saw mentioned in passing, or in a comparison of what was rejected.
    """
    if filters is None:
        return []
    violations: list[Violation] = []
    for pid in cited_products:
        if not catalog.product_exists(pid):
            continue
        product = catalog.get_product(pid)
        for reason in catalog.explain_exclusion(product, filters):
            violations.append(
                Violation("constraint_violation", f"[{pid}] recommended but {reason}")
            )
    return violations


def _normalise_figure(figure: str) -> str:
    """Canonical pence value, so figures compare by what they mean.

    '£100', '£100.00' and '100.00 GBP' are the same amount written three
    ways. Comparing the stripped strings made them three different things,
    which meant a budget of £100.00 in the findings did not ground the model
    writing '£100' - a false rejection that is invisible until you look.
    """
    digits = re.sub(r"[^\d.]", "", figure)
    if not digits:
        return ""
    try:
        return str(int(round(float(digits) * 100)))
    except ValueError:
        return digits


def _cited_product_prices(cited_products: Sequence[str]) -> frozenset[str]:
    """Canonical pence prices of the products this answer recommends.

    These specifically must never appear as literals. They are the numbers
    the shopper will act on, so they have to come from products.json at
    render time through a {{price:P-xxx}} placeholder - otherwise the context
    can talk the checker out of its own rule, and a findings line reading
    "ours £89.99" would license the model to write that price in prose.

    Scoped to *cited* products rather than the whole catalogue, which was the
    first attempt. Competitor prices collide with catalogue prices more often
    than you would guess - in this data a rival sells the Fellside at £89.99,
    which happens to be the Ridgeline's own price - and a blanket rule
    rejected a correctly quoted market range as an invented price.
    """
    prices: set[str] = set()
    for product_id in cited_products:
        if catalog.product_exists(product_id):
            prices.add(str(catalog.get_product(product_id).price_pence))
    return frozenset(prices)


def check_literal_prices(
    text: str,
    source_texts: Sequence[str],
    cited_products: Sequence[str] = (),
) -> list[Violation]:
    """Flag a currency figure the model wrote rather than read.

    A figure is grounded if it appears **anywhere the model was shown** -
    the retrieved sources, and also the findings block the assemble node
    builds. It works because of a decision made back in embeddings.py:
    **product documents deliberately exclude price**.

    So a product's price can never be found in a product source and is always
    flagged - it must come through a {{price:P-xxx}} placeholder. Whereas
    "4.99 GBP" appears verbatim in POL-05's body, so quoting it in an answer
    that cites POL-05 is reading, not inventing.

    The findings block matters just as much, and testing the assemble
    prompt's own examples against this function is what revealed it: four of
    seven were rejected for echoing the shopper's budget ("over the £100 you
    set") or quoting the market range. Both are legitimate - the budget came
    from the shopper and the range from market_prices.json - and both would
    have produced pointless retries at the cutover, presenting as "the model
    keeps failing validation".

    Citation checking stays strict regardless: only figure-grounding is
    widened by context.
    """
    haystack = " ".join(source_texts)
    grounded = {_normalise_figure(f) for f in LITERAL_PRICE.findall(haystack)}
    # Bare decimals in source text count too: POL-05 writes "4.99 GBP", but a
    # source might equally say "a 4.99 charge".
    grounded |= set(re.findall(r"\d[\d,]*\.\d{2}", haystack))

    protected = _cited_product_prices(cited_products)
    violations: list[Violation] = []
    for figure in dict.fromkeys(LITERAL_PRICE.findall(text)):
        value = _normalise_figure(figure)
        if value in protected:
            violations.append(
                Violation(
                    "literal_price",
                    f"{figure!r} is the price of a product you recommended; use "
                    "{{price:P-xxx}} so it is rendered from products.json",
                )
            )
            continue
        if value in grounded:
            continue
        violations.append(
            Violation(
                "literal_price",
                f"{figure!r} appears in nothing the model was shown",
            )
        )
    return violations


# ===========================================================================
# Validation
# ===========================================================================


def validate(
    raw_text: str,
    *,
    products: Sequence[RetrievedProduct] = (),
    policies: Sequence[RetrievedPolicy] = (),
    filters: ProductFilters | None = None,
    context_texts: Sequence[str] = (),
) -> GroundingResult:
    """Run every check against one generated answer.

    Takes the retrieved objects rather than bare ids because the checks need
    two things from them: which ids were shown to the model, and what text it
    was shown. The second is what makes the literal-price check precise.
    """
    allowed_products = [p.product_id for p in products]
    allowed_policies = [p.policy_id for p in policies]
    # Figure-grounding considers everything the model was shown, including
    # the findings block (the shopper's budget, the market range). Citation
    # checking below still uses only the retrieved ids.
    source_texts = (
        [p.source_text for p in products]
        + [p.source_text for p in policies]
        + list(context_texts)
    )

    cited_products, cited_policies = extract_citations(raw_text)

    violations: list[Violation] = []
    violations += check_literal_prices(raw_text, source_texts, cited_products)
    violations += check_citations(
        cited_products, cited_policies, allowed_products, allowed_policies
    )
    violations += check_constraints(cited_products, filters)

    text, price_violations = substitute_prices(raw_text)
    violations += price_violations

    valid_products = [p for p in cited_products if p in set(allowed_products)]
    valid_policies = [p for p in cited_policies if p in set(allowed_policies)]

    return GroundingResult(
        text=text,
        ok=not violations,
        product_ids=valid_products,
        policy_ids=valid_policies,
        sources=build_sources(valid_products, valid_policies),
        violations=violations,
    )


def correction_note(violations: Sequence[Violation]) -> str:
    """The note attached to a retry.

    Names each problem specifically. "Your answer was invalid" gives the
    model nothing to act on; "[P-999] is not a real product" does.
    """
    problems = "\n".join(f"- {v}" for v in violations)
    return (
        "<correction>\n"
        "Your previous answer had these problems:\n"
        f"{problems}\n\n"
        "Rewrite it. Cite only ids that appear in <sources>. Write product "
        "prices as {{price:P-xxx}} placeholders, never as numbers. Do not "
        "recommend anything that fails the shopper's stated requirements.\n"
        "</correction>"
    )


def ground(
    generate: Callable[[str | None], str],
    *,
    products: Sequence[RetrievedProduct] = (),
    policies: Sequence[RetrievedPolicy] = (),
    filters: ProductFilters | None = None,
    context_texts: Sequence[str] = (),
    fallback: str = DEFAULT_FALLBACK,
) -> GroundingResult:
    """Generate, validate, retry once, then fall back.

    Args:
        generate: Called with ``None`` first, then with a correction note if
            the first answer failed validation. Returns raw model text.

    The retry is bounded at one. Beyond that the problem is the prompt or the
    sources, not the sample, and spending more calls on it is a way of
    turning a visible failure into an expensive invisible one.
    """
    first = validate(
        generate(None),
        products=products,
        policies=policies,
        filters=filters,
        context_texts=context_texts,
    )
    if first.ok:
        return first

    second = validate(
        generate(correction_note(first.violations)),
        products=products,
        policies=policies,
        filters=filters,
        context_texts=context_texts,
    )
    second.attempts = 2
    if second.ok:
        return second

    # Both attempts failed. Say nothing rather than something wrong.
    return GroundingResult(
        text=fallback,
        ok=False,
        violations=first.violations + second.violations,
        fallback_used=True,
        attempts=2,
    )
