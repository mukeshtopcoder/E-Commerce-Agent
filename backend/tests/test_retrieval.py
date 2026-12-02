"""Retrieval tests.

These lock down the behaviour Phase 1 established. Most of them encode a
specific thing that was *measured* during the build rather than assumed, so
a regression shows up as a named failure instead of a slightly worse demo.

The one to care about most is ``test_every_record_retrieves_itself``. FAISS
returns row numbers, not ids. If a future edit makes the vectors and the id
list disagree, nothing raises - searches just return the wrong records with
entirely plausible scores. No other kind of checking catches that.
"""

from __future__ import annotations

import numpy as np
import pytest

from app.config import REPO_ROOT
from app.rag import embeddings as emb
from app.rag import index as vindex
from app.rag import retrieve as R
from app.schemas import DeliveryOption, Intent
from app.services import catalog
from app.services.catalog import ProductFilters

# The demo goal, in the form the orchestrator will produce.
DEMO_INTENT = Intent(
    item_type="jacket",
    category="jackets",
    max_price=100.0,
    must_have=["waterproof"],
    season="winter",
    activity="hiking",
)
DEMO_FILTERS = ProductFilters.from_intent(DEMO_INTENT)
DEMO_QUERY = "waterproof jacket for winter hiking"

#: The three jackets that satisfy every hard constraint. If this set changes,
#: either the catalogue or the filters changed, and the demo narrative moved
#: with it - which is worth knowing deliberately rather than discovering.
EXPECTED_SURVIVORS = {"P-001", "P-002", "P-003"}


# ===========================================================================
# Catalogue integrity
# ===========================================================================


class TestCatalogueIntegrity:
    def test_expected_shape(self, products, policies):
        assert len(products) == 40
        assert len(policies) == 8
        assert [p.id for p in products] == [f"P-{i:03d}" for i in range(1, 41)]
        assert [p.id for p in policies] == [f"POL-{i:02d}" for i in range(1, 9)]

    def test_category_mix_matches_the_plan(self, products):
        counts: dict[str, int] = {}
        for p in products:
            counts[p.category] = counts.get(p.category, 0) + 1
        assert counts == {
            "jackets": 10,
            "footwear": 7,
            "midlayers": 6,
            "trousers": 5,
            "accessories": 7,
            "bags": 5,
        }

    def test_every_product_image_exists(self, products):
        """The image field is the one catalogue field backed by a real file.

        It was a dangling reference for a while; this keeps it from becoming
        one again at step 51, forty steps from where the cause would be.
        """
        public = REPO_ROOT / "frontend" / "public"
        missing = [p.id for p in products if not (public / p.image.lstrip("/")).exists()]
        assert missing == []

    def test_hygiene_items_are_governed_by_pol03(self, products):
        pol03 = catalog.get_policy("POL-03")
        tagged = [p for p in products if "hygiene_nonreturnable" in p.policy_tags]
        assert len(tagged) == 5
        assert all(pol03.applies_to_category(p.category) for p in tagged)

    def test_warranty_items_are_governed_by_pol06(self, products):
        pol06 = catalog.get_policy("POL-06")
        tagged = [p for p in products if "warranty_2y" in p.policy_tags]
        uncovered = [p.id for p in tagged if not pol06.applies_to_category(p.category)]
        assert uncovered == []

    def test_delivery_policy_text_matches_the_code(self):
        """POL-04/05 quote fees that DeliveryOption also hard-codes.

        Two sources for one number is a drift risk; this is the cheap guard.
        """
        standard = DeliveryOption()
        express = DeliveryOption(option="express", fee=4.99, eta_days="next working day")
        assert standard.fee_pence == 0
        assert express.fee_pence == 499
        assert "free of charge" in catalog.get_policy("POL-04").body
        assert "3 to 5 working days" in catalog.get_policy("POL-04").body
        assert "4.99 GBP" in catalog.get_policy("POL-05").body
        assert "next working day" in catalog.get_policy("POL-05").body


# ===========================================================================
# Hard filters - what embeddings cannot enforce
# ===========================================================================


class TestHardFilters:
    def test_demo_query_survivors(self):
        kept = {p.id for p in catalog.filter_products(DEMO_FILTERS)}
        assert kept == EXPECTED_SURVIVORS

    @pytest.mark.parametrize(
        "product_id, expected_reason",
        [
            # The painful one: 2.00 over, and the best-rated winter shell here.
            ("P-004", "over budget by £2.00"),
            ("P-005", "over budget by £4.95"),
            # Cheaper and well rated, but water-RESISTANT. A string check
            # excludes it; a similarity score would not.
            ("P-006", "not waterproof"),
            # In budget, waterproof, winter - and zero units in every size.
            ("P-010", "out of stock"),
            # Right spec, wrong season.
            ("P-008", "not rated for winter"),
        ],
    )
    def test_near_miss_excluded_for_the_right_reason(self, product_id, expected_reason):
        product = catalog.get_product(product_id)
        reasons = catalog.explain_exclusion(product, DEMO_FILTERS)
        assert expected_reason in reasons
        assert product.id not in {p.id for p in catalog.filter_products(DEMO_FILTERS)}

    def test_size_level_stock_is_respected(self):
        """P-002 is in stock overall but has zero units in M.

        'Available' at product level and 'available in the size you want' are
        different questions, and only the second one matters to a shopper.
        """
        assert catalog.get_product("P-002").in_stock is True
        assert catalog.stock_for("P-002", "M") == 0

        wants_m = ProductFilters(category="jackets", must_have=("waterproof",), size="M")
        assert "P-002" not in {p.id for p in catalog.filter_products(wants_m)}

        wants_l = ProductFilters(category="jackets", must_have=("waterproof",), size="L")
        assert "P-002" in {p.id for p in catalog.filter_products(wants_l)}

    def test_catalogue_features_are_normalised(self):
        """P-002's JSON says "Waterproof"; the filter looks for "waterproof".

        The schema lowercases on load, so a capital letter in hand-written
        data can never silently drop a product from results.
        """
        product = catalog.get_product("P-002")
        assert "waterproof" in product.features
        assert all(f == f.lower() for f in product.features)
        assert all(s == s.lower() for s in product.season)

        matched = catalog.filter_products(ProductFilters(must_have=("waterproof",)))
        assert "P-002" in {p.id for p in matched}

    def test_colour_matching_is_case_insensitive(self):
        """Colours are NOT normalised by the schema, so the filter must cope."""
        assert "blue" in catalog.get_product("P-002").colours
        for spelling in ("blue", "Blue", "BLUE"):
            matched = catalog.filter_products(
                ProductFilters(category="jackets", colour=spelling)
            )
            assert "P-002" in {p.id for p in matched}, spelling


# ===========================================================================
# Relaxation
# ===========================================================================


class TestRelaxation:
    def test_budget_is_not_relaxable(self):
        """Not a convention - a type error.

        Recommending something the shopper said they cannot afford is worse
        than returning nothing, so the budget is absent from the soft-filter
        order and asking to drop it raises.
        """
        with pytest.raises(ValueError, match="never relaxed"):
            DEMO_FILTERS.relax("max_price_pence")

    def test_soft_filters_are_relaxable(self):
        assert R.SOFT_FILTER_ORDER == ("activity", "season", "colour")
        relaxed = DEMO_FILTERS.relax("activity")
        assert relaxed.activity is None
        assert relaxed.max_price_pence == DEMO_FILTERS.max_price_pence

    @pytest.mark.slow
    def test_ladder_drops_activity_first_and_keeps_the_budget(self, vector_indexes):
        tight = ProductFilters.from_intent(
            Intent(
                category="jackets",
                max_price=70.0,
                must_have=["waterproof"],
                season="winter",
                activity="climbing",
                colour="red",
            )
        )
        assert catalog.filter_products(tight) == []

        result = R.search_products("waterproof climbing jacket", tight)

        assert result.results, "relaxation should have found something"
        assert result.relaxation is not None
        assert result.relaxation.dropped == ["activity"]
        # The constraint that must never move.
        assert result.filters_used.max_price_pence == 7000
        assert result.filters_used.season == "winter"
        assert all(
            catalog.get_product(r.product_id).price_pence <= 7000 for r in result.results
        )

    @pytest.mark.slow
    def test_relaxation_note_says_what_was_given_up(self, vector_indexes):
        tight = ProductFilters.from_intent(
            Intent(category="jackets", max_price=70.0, must_have=["waterproof"],
                   season="winter", activity="climbing")
        )
        note = R.search_products("jacket", tight).relaxation
        assert note is not None
        assert "activity" in note.reason
        assert "budget was not changed" in note.reason


# ===========================================================================
# Index integrity - the invisible failure
# ===========================================================================


@pytest.mark.slow
class TestIndexIntegrity:
    def test_every_record_retrieves_itself(self, product_index, policy_index):
        """Embed a record's own document; it must come back at rank 1.

        This is the row-to-id mapping guard. An off-by-one anywhere in the
        index build produces confidently wrong results with no error, and
        this is the only test that would notice.
        """
        for index, doc_fn in (
            (product_index, emb.product_document),
            (policy_index, emb.policy_document),
        ):
            for record_id in index.ids:
                hits = index.search(emb.embed_query(index.document(record_id)), k=1)
                assert hits, f"{record_id} returned nothing"
                assert hits[0].record_id == record_id, (
                    f"{record_id} retrieved {hits[0].record_id} - the row-to-id "
                    "mapping is wrong"
                )
                assert hits[0].score == pytest.approx(1.0, abs=1e-4)

    def test_vectors_are_normalised(self, products):
        """Without this, IndexFlatIP measures inner product, not cosine.

        Nothing errors if it is skipped. Long documents just quietly rank
        higher than they should.
        """
        vectors = emb.embed_texts([emb.product_document(p) for p in products])
        norms = np.linalg.norm(vectors, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-4)
        assert emb.is_normalised(vectors)

    def test_price_and_stock_are_not_embedded(self, products):
        """Budget is enforced in integer pence by code.

        Putting a price in the vector invites similarity to influence an
        affordability decision - the inversion filter-then-rank prevents.
        """
        document = emb.product_document(catalog.get_product("P-002"))
        assert "89.99" not in document
        assert "stock" not in document.lower()

    @pytest.mark.parametrize(
        "label, mutate",
        [
            ("length mismatch", lambda ids, vecs, docs: (ids[:5], vecs, docs)),
            ("duplicate ids", lambda ids, vecs, docs: (["P-001"] * len(ids), vecs, docs)),
            ("un-normalised", lambda ids, vecs, docs: (ids, vecs * 2.0, docs)),
            ("wrong dimension", lambda ids, vecs, docs: (ids, vecs[:, :128], docs)),
        ],
    )
    def test_inconsistent_index_is_rejected(self, products, label, mutate):
        docs = [emb.product_document(p) for p in products]
        ids = [p.id for p in products]
        vecs = emb.embed_texts(docs)
        bad_ids, bad_vecs, bad_docs = mutate(ids, vecs, docs)
        with pytest.raises(vindex.IndexError_):
            vindex.VectorIndex("test", bad_ids, bad_vecs, bad_docs)

    def test_unindexed_id_is_detected(self, product_index):
        """A filter returning something unindexed means a stale index."""
        with pytest.raises(vindex.IndexError_, match="out of date"):
            product_index.search_within(emb.embed_query("anything"), ["P-999"], k=1)


# ===========================================================================
# Ranking only the allowed set
# ===========================================================================


@pytest.mark.slow
class TestRankingWithinFilters:
    def test_demo_query_ranking(self, vector_indexes):
        result = R.search_products(DEMO_QUERY, DEMO_FILTERS)
        assert {r.product_id for r in result.results} == EXPECTED_SURVIVORS
        scores = [r.score for r in result.results]
        assert scores == sorted(scores, reverse=True)

    def test_narrow_filter_still_returns_results(self, product_index):
        """The case that justifies search_within existing.

        Top-k-then-discard reports 'no bags' while holding five of them,
        because the k nearest neighbours to a jacket query are all jackets.
        Raising k does not fix the algorithm.
        """
        bags = [p.id for p in catalog.filter_products(ProductFilters(category="bags"))]
        assert len(bags) == 5

        query = emb.embed_query(DEMO_QUERY)
        naive = [h.record_id for h in product_index.search(query, k=3) if h.record_id in bags]
        assert naive == [], "precondition: the global top 3 contains no bags"

        correct = product_index.search_within(query, bags, k=3)
        assert len(correct) == 3
        assert all(h.record_id in bags for h in correct)

    def test_results_never_violate_the_filters(self, vector_indexes):
        result = R.search_products(DEMO_QUERY, DEMO_FILTERS)
        for retrieved in result.results:
            product = catalog.get_product(retrieved.product_id)
            assert product.price_pence <= 10000
            assert "waterproof" in product.features
            assert product.in_stock
            assert catalog.explain_exclusion(product, DEMO_FILTERS) == []

    def test_source_text_is_what_was_embedded(self, vector_indexes):
        """The model must cite from the same text the retriever matched on."""
        result = R.search_products(DEMO_QUERY, DEMO_FILTERS)
        for retrieved in result.results:
            expected = emb.product_document(catalog.get_product(retrieved.product_id))
            assert retrieved.source_text == expected


# ===========================================================================
# Policy scoping
# ===========================================================================


@pytest.mark.slow
class TestPolicyScoping:
    HYGIENE_ITEMS = ["P-018", "P-021", "P-029", "P-033", "P-034"]
    NON_HYGIENE_SAME_CATEGORIES = ["P-019", "P-020", "P-022", "P-023", "P-030", "P-031", "P-032"]

    @pytest.mark.parametrize("product_id", HYGIENE_ITEMS)
    def test_hygiene_policy_reaches_hygiene_items(self, product_id, vector_indexes):
        got = [p.policy_id for p in R.search_policies("can I return this?", product_id=product_id)]
        assert "POL-03" in got

    @pytest.mark.parametrize("product_id", NON_HYGIENE_SAME_CATEGORIES)
    def test_hygiene_policy_excluded_for_non_hygiene_items(self, product_id, vector_indexes):
        """The harmful answer this scoping exists to prevent.

        Gloves, beanies and fleeces share a category with socks and base
        layers. Category-level scoping told the customer they could not
        return their gloves. Tag-level scoping does not.
        """
        got = [p.policy_id for p in R.search_policies("can I return this?", product_id=product_id)]
        assert "POL-03" not in got, f"{product_id} is not a hygiene item"

    @pytest.mark.parametrize(
        "question, product_id, expected_policy",
        [
            ("Can I return the socks?", "P-029", "POL-03"),
            ("Can I return the gloves?", "P-030", "POL-01"),
            ("Can I return this base layer?", "P-018", "POL-03"),
            ("Can I return the fleece?", "P-019", "POL-01"),
            ("the sole came off my boots", "P-011", "POL-06"),
            ("my zip broke after a year", "P-002", "POL-06"),
            ("how long does delivery take?", "P-002", "POL-04"),
            ("can you match a cheaper price?", "P-002", "POL-07"),
            ("I want to swap for a larger size", "P-002", "POL-02"),
        ],
    )
    def test_recall_at_k(self, question, product_id, expected_policy, vector_indexes):
        """Measured at 9/9 when built. The plan's target is 0.9."""
        got = [p.policy_id for p in R.search_policies(question, product_id=product_id)]
        assert expected_policy in got

    def test_policies_outside_the_category_are_excluded(self, vector_indexes):
        """POL-03 does not govern footwear, so it is not a weak answer there.

        It is the wrong document, and offering it as a source invites a
        citation that should never happen.
        """
        got = [p.policy_id for p in R.search_policies("the sole came off my boots",
                                                      category="footwear")]
        assert "POL-03" not in got
        assert got[0] == "POL-06"

    def test_boost_has_no_effect_on_known_cases(self, vector_indexes):
        """Documents a measurement, so nobody tunes an inert knob expecting results.

        If this test ever fails, the boost has started mattering - which is
        interesting and worth looking at rather than a regression.
        """
        question, product_id = "Can I return the socks?", "P-029"
        original = R.SPECIFIC_POLICY_BOOST
        try:
            outcomes = set()
            for boost in (0.0, 0.1, 0.4):
                R.SPECIFIC_POLICY_BOOST = boost
                outcomes.add(
                    tuple(p.policy_id for p in R.search_policies(question, product_id=product_id))
                )
            assert len(outcomes) == 1
        finally:
            R.SPECIFIC_POLICY_BOOST = original


# ===========================================================================
# No results
# ===========================================================================


@pytest.mark.slow
class TestNoResults:
    def test_impossible_filters_still_explain_themselves(self, vector_indexes):
        """'The cheapest waterproof jacket is 49.99' beats 'no results'."""
        impossible = ProductFilters.from_intent(
            Intent(category="jackets", max_price=20.0, must_have=["waterproof"])
        )
        result = R.search_products("cheap waterproof jacket", impossible)
        assert result.results == []
        assert result.near_misses, "a dead end should still be explainable"
        budget_misses = [m for m in result.near_misses if "over budget" in m.reason]
        assert budget_misses

    def test_unknown_product_ids_are_skipped_not_raised(self, vector_indexes):
        """A hallucinated id is the grounding checker's problem, not retrieval's."""
        got = R.get_products_by_id(["P-007", "P-999", "P-029"])
        assert [g.product_id for g in got] == ["P-007", "P-029"]
