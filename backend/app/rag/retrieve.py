"""Retrieval: the two tools the agents actually call.

``search_products`` and ``search_policies`` are the public surface. Everything
below them - filters, embeddings, FAISS - is composition.

----------------------------------------------------------------------------
Hybrid retrieval, in order
----------------------------------------------------------------------------
1. **Filter** in Python on structured fields. Budget, stock, category and
   required features are facts, not similarities.
2. **Relax** if nothing survives: drop soft constraints one at a time, in a
   fixed order, and record what was dropped. Never the budget.
3. **Rank** the survivors by cosine similarity to the query.

Step 1 decides what is *allowed*; step 3 decides what is *most relevant*
among what remains. Reversing them is how an assistant recommends a jacket
the shopper has already said they cannot afford.

----------------------------------------------------------------------------
Policy scoping: exclusion, then preference
----------------------------------------------------------------------------
The design describes the ``applies_to`` match as a boost. For policies that
conflates two different things:

* A policy whose ``applies_to`` does not cover the product's category **does
  not apply**. POL-03 (hygiene) is not a weak answer for a question about
  boots - it is the wrong document, and putting it in the <sources> block
  invites a citation that should never happen. So a category mismatch is a
  hard exclusion.

* Among policies that *do* apply, a product-specific rule should outrank a
  general one. That is a genuine ranking preference, so it stays a boost.

The boost is deliberately small. Too large and "can I return the gloves?"
retrieves the hygiene policy simply because gloves are accessories, which
would produce a confident wrong answer.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.config import settings
from app.rag import embeddings as emb
from app.rag import index as vindex
from app.schemas import NearMiss, RelaxationNote, RetrievedPolicy, RetrievedProduct
from app.services import catalog
from app.services.catalog import SOFT_FILTER_ORDER, ProductFilters

#: Added to the similarity of a policy that names this product's category
#: explicitly, over one that applies to everything.
#:
#: Measured, not guessed: across the six policy questions in
#: tests/test_retrieval.py this changes no outcome at any value from 0.00 to
#: 0.40. The hard exclusions below do the real work. It is kept at a small
#: value as a tie-breaker for cases the test set does not cover, and is
#: explicitly NOT the mechanism anything depends on.
SPECIFIC_POLICY_BOOST = 0.10

#: Below this similarity, an unconstrained search is answering a question
#: about something we do not sell.
#:
#: Measured, not guessed. Across real queries the top result scores 0.44 to
#: 0.70; for kayaks, tents, bicycles and laptops it scores 0.12 to 0.34. The
#: floor sits in the gap.
#:
#: Without it, "do you sell kayaks?" returns eight products - the nearest
#: things in a catalogue that contains no kayaks - which is precisely the
#: invention the no-answer cases exist to prevent.
MIN_RELEVANCE = 0.38

#: Policies that apply only to products carrying a matching tag.
#:
#: ``applies_to`` is category-level, which is too coarse for hygiene. Gloves,
#: beanies and fleeces are "accessories" and "midlayers" alongside socks and
#: base layers, but they are not worn next to the skin - so POL-03 does not
#: govern them, and retrieving it for "can I return the gloves?" produces a
#: confidently wrong answer.
#:
#: The catalogue already records this precisely, per product, in
#: ``policy_tags``. Using it turns a near-miss into an exclusion.
TAG_GATED_POLICIES: dict[str, frozenset[str]] = {
    "POL-03": frozenset({"hygiene_nonreturnable"}),
    "POL-06": frozenset({"warranty_2y", "warranty_lifetime"}),
}


@dataclass(frozen=True, slots=True)
class ProductRetrieval:
    """What a product search returned, and how it got there."""

    results: list[RetrievedProduct] = field(default_factory=list)
    filters_used: ProductFilters = field(default_factory=ProductFilters)
    relaxation: RelaxationNote | None = None
    near_misses: list[NearMiss] = field(default_factory=list)
    considered: int = 0
    #: True when results were discarded for being too dissimilar - the
    #: shopper asked about something this shop does not sell. Different from
    #: an empty result for filter reasons, and the answer should say so
    #: differently.
    off_catalogue: bool = False

    @property
    def ids(self) -> list[str]:
        return [r.product_id for r in self.results]

    @property
    def is_empty(self) -> bool:
        return not self.results


# ===========================================================================
# Products
# ===========================================================================


def _relax_until_match(filters: ProductFilters) -> tuple[ProductFilters, list[str]]:
    """Drop soft constraints until something matches.

    Returns the filters that produced a result and the list of fields given
    up, in the order they were dropped. The budget is not in
    ``SOFT_FILTER_ORDER``, so it cannot be dropped here even by mistake.
    """
    if catalog.filter_products(filters):
        return filters, []

    dropped: list[str] = []
    current = filters
    for field_name in SOFT_FILTER_ORDER:
        if getattr(current, field_name) is None:
            continue
        current = current.relax(field_name)
        dropped.append(field_name)
        if catalog.filter_products(current):
            return current, dropped

    # Nothing left to relax. Return the fully relaxed filters so the caller
    # can report honestly that even the widest search found nothing.
    return current, dropped


def _collect_near_misses(filters: ProductFilters, kept: set[str]) -> list[NearMiss]:
    """Products that are the right *kind* of thing but failed one constraint.

    Products in another category are excluded from consideration entirely.
    A dry bag is not a near miss for "waterproof jacket under 20 pounds" just
    because it happens to be cheap - and since misses are ordered by price,
    letting category failures in means the cheapest irrelevant product wins
    and the answer becomes "nothing matched; closest was a dry bag".

    What a shopper wants to hear is "the cheapest waterproof jacket is
    49.99", so the pool is restricted to the category they asked for.
    """
    pool = catalog.all_products()
    if filters.category is not None:
        wanted = filters.category.strip().lower()
        pool = tuple(p for p in pool if p.category == wanted)

    misses: list[NearMiss] = []
    for product in pool:
        if product.id in kept:
            continue
        reasons = catalog.explain_exclusion(product, filters)
        if len(reasons) == 1:
            misses.append(NearMiss(product_id=product.id, reason=reasons[0]))
    return sorted(misses, key=lambda m: catalog.get_product(m.product_id).price_pence)


def search_products(
    query: str,
    filters: ProductFilters | None = None,
    k: int | None = None,
) -> ProductRetrieval:
    """Find products meeting the hard constraints, ranked by fit.

    Args:
        query: Natural-language description, used only for ranking.
        filters: Hard constraints. ``None`` means no constraints at all,
            which is almost never what an agent wants.
        k: How many to return. Defaults to ``TOP_K_PRODUCTS``.

    The returned object carries the relaxation note and near misses as well
    as the results, because "we found nothing under 70 pounds, but widening
    to any activity found one" is a better answer than an empty list.
    """
    filters = filters or ProductFilters()
    k = k if k is not None else settings.TOP_K_PRODUCTS

    effective, dropped = _relax_until_match(filters)
    allowed = catalog.filter_products(effective)

    relaxation = None
    if dropped:
        relaxation = RelaxationNote(
            dropped=dropped,
            reason=(
                "Nothing matched every requirement, so "
                + " and then ".join(dropped)
                + " was relaxed. The budget was not changed."
            ),
        )

    if not allowed:
        return ProductRetrieval(
            results=[],
            filters_used=effective,
            relaxation=relaxation,
            near_misses=_collect_near_misses(effective, set()),
            considered=0,
        )

    index = vindex.product_index()
    hits = index.search_within(emb.embed_query(query), [p.id for p in allowed], k=k)

    # A search with no category and no required features is answering an
    # open question, and a weak top match means the catalogue has nothing of
    # that kind. With filters in play the filters already guarantee
    # relevance, and a low score only means the wording was vague.
    unconstrained = filters.category is None and not filters.must_have
    if unconstrained and hits and hits[0].score < MIN_RELEVANCE:
        return ProductRetrieval(
            results=[],
            filters_used=effective,
            relaxation=relaxation,
            near_misses=[],
            considered=len(allowed),
            off_catalogue=True,
        )

    results = [
        RetrievedProduct(
            product_id=h.record_id,
            score=h.score,
            # The exact text that was embedded, so the model cites from the
            # same document the retriever matched on.
            source_text=index.document(h.record_id),
        )
        for h in hits
    ]

    return ProductRetrieval(
        results=results,
        filters_used=effective,
        relaxation=relaxation,
        near_misses=_collect_near_misses(effective, {p.id for p in allowed}),
        considered=len(allowed),
    )


def get_products_by_id(product_ids: list[str]) -> list[RetrievedProduct]:
    """Fetch specific products as retrieval results.

    For the ``product_question`` route - "is P-007 breathable?" - where the
    shopper named the product and there is nothing to search for. Unknown ids
    are skipped rather than raising: a model citing a product that does not
    exist is the grounding checker's problem, not retrieval's.
    """
    index = vindex.product_index()
    out: list[RetrievedProduct] = []
    for pid in product_ids:
        if not catalog.product_exists(pid) or not index.contains(pid):
            continue
        out.append(
            RetrievedProduct(product_id=pid, score=1.0, source_text=index.document(pid))
        )
    return out


# ===========================================================================
# Policies
# ===========================================================================


def search_policies(
    query: str,
    category: str | None = None,
    product_id: str | None = None,
    k: int | None = None,
) -> list[RetrievedPolicy]:
    """Find the policies that answer a question.

    Scoping runs at whichever precision the caller can supply:

    * ``product_id`` - best. Uses the product's own ``policy_tags``, so the
      hygiene policy reaches socks but not gloves, even though both are
      accessories. Also supplies the category.
    * ``category`` - coarser. Excludes policies that do not govern the
      category at all. Use when the question is about a category rather than
      a specific item.
    * neither - no scoping. Raw semantic search over all eight policies.

    Exclusions are hard, not penalties: a policy that does not govern the
    product is the wrong document, and putting it in the <sources> block is
    an invitation to cite it.
    """
    k = k if k is not None else settings.TOP_K_POLICIES
    index = vindex.policy_index()

    product_tags: frozenset[str] | None = None
    if product_id is not None and catalog.product_exists(product_id):
        product = catalog.get_product(product_id)
        product_tags = frozenset(product.policy_tags)
        category = category or product.category

    # Score every policy - there are eight, so there is no reason to top-k.
    hits = index.search(emb.embed_query(query), k=len(index))
    scores = {h.record_id: h.score for h in hits}

    scored: list[tuple[float, RetrievedPolicy]] = []
    for policy in catalog.all_policies():
        if category is not None and not policy.applies_to_category(category):
            continue

        # Tag gating, when we know the specific product. This is what keeps
        # POL-03 away from gloves.
        if product_tags is not None and policy.id in TAG_GATED_POLICIES:
            if not (product_tags & TAG_GATED_POLICIES[policy.id]):
                continue

        score = scores.get(policy.id, 0.0)
        if category is not None and "all" not in policy.applies_to:
            score += SPECIFIC_POLICY_BOOST

        scored.append(
            (
                score,
                RetrievedPolicy(
                    policy_id=policy.id,
                    score=score,
                    source_text=index.document(policy.id),
                ),
            )
        )

    scored.sort(key=lambda pair: -pair[0])
    return [policy for _, policy in scored[:k]]
