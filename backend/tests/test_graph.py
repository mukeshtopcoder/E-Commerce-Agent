"""The nodes and the compiled graph.

Three of these guard bugs that only appeared once the graph existed, and that
no amount of testing the nodes in isolation would have found:

* ``test_refine_carries_the_previous_intent`` - a refine returned only the
  changed field, so a jacket search became a merino neck gaiter.
* ``test_product_question_does_not_apply_constraints`` - "is P-007
  breathable?" parsed "breathable" as a *required* feature, so answering
  honestly about a jacket that is not breathable was rejected as
  recommending an unsuitable product.
* ``test_trace_accumulates_across_nodes`` - the reducers. A hand-rolled
  harness using dict.update() replaces rather than reduces, so this is the
  only place ``operator.add`` is proven where it actually runs.
"""

from __future__ import annotations

import pytest

from app.graph.build import ROUTE_ENTRY, build_graph, thread_config
from app.graph.nodes.assemble import _effective_filters, build_findings
from app.graph.nodes.discovery import build_query, discovery_node
from app.graph.nodes.orchestrator import orchestrator_node
from langgraph.types import Command

from app.graph.state import initial_state, turn_reset
from app.llm_stub import StubBehaviour, behaving_as
from app.schemas import Cart, CartLine, Intent, RetrievedProduct, Route
from app.services import catalog

pytestmark = pytest.mark.slow

GOAL = "I need a waterproof jacket under \u00a3100 for winter hiking"


@pytest.fixture(scope="module")
def graph(vector_indexes):
    """A graph with its own checkpointer, isolated from other modules."""
    return build_graph()


def _turn(graph, text: str, thread: str, first: bool = True):
    payload = (
        initial_state("s_test", text) if first else {"messages": [("human", text)]}
    )
    return graph.invoke(payload, thread_config(thread))


# ===========================================================================
# Routing
# ===========================================================================


class TestRouting:
    def test_every_route_has_a_destination(self):
        """A missing key is a KeyError deep inside LangGraph at runtime."""
        assert [r.value for r in Route if r.value not in ROUTE_ENTRY] == []

    @pytest.mark.parametrize(
        "text, expected",
        [
            ("I need a waterproof jacket under £100 for winter hiking",
             Route.FIND_AND_RECOMMEND),
            ("can I return the socks?", Route.POLICY_QUESTION),
            ("how long does delivery take?", Route.POLICY_QUESTION),
            ("is P-007 breathable?", Route.PRODUCT_QUESTION),
            ("write me a poem about mountains", Route.OUT_OF_SCOPE),
        ],
    )
    def test_turn_routes_correctly(self, graph, text, expected):
        result = _turn(graph, text, f"r-{abs(hash(text))}")
        assert result["route"] == expected

    def test_every_route_produces_an_answer(self, graph):
        for i, text in enumerate([
            "I need a waterproof jacket under £100 for winter hiking",
            "can I return the socks?",
            "is P-007 breathable?",
            "write me a poem",
        ]):
            result = _turn(graph, text, f"ans-{i}")
            assert result["recommendation"] is not None
            assert result["recommendation"].text.strip()

    def test_full_recommendation_also_checks_policies(self, graph):
        """A find turn runs Policy; a refine or product question does not -
        a returns paragraph is noise when narrowing a search."""
        found = _turn(graph, "waterproof jacket under £100 for winter hiking", "pol-1")
        assert "policy" in {e.agent for e in found["trace"]}

        asked = _turn(graph, "is P-007 breathable?", "pol-2")
        assert "policy" not in {e.agent for e in asked["trace"]}

    @pytest.mark.parametrize(
        "text",
        [
            "check out with express delivery",
            "place my order with next day delivery",
            "confirm my order",
        ],
    )
    def test_an_instruction_to_buy_beats_a_topic_word(self, graph, text):
        """"Check out with express delivery" is an instruction, not a question
        about delivery.

        The policy topics used to be matched before checkout, so "deliver"
        caught the phrase and a shopper who asked to buy got the returns policy
        read back instead. An explicit action phrase wins; nobody asking what
        the delivery policy is writes "check out".

        Driven through the real graph with a filled cart, because the route
        also depends on cart state - checkout with an empty cart is correctly
        a cart action, there being nothing yet to check out.
        """
        thread = f"buy-{abs(hash(text))}"
        config = thread_config(thread)
        graph.invoke(initial_state("s_test", GOAL), config)
        graph.invoke(Command(resume={"decision": "approve"}), config)
        assert graph.get_state(config).values["cart"].lines, "the cart did not fill"

        result = graph.invoke({"messages": [("human", text)]}, config)
        assert result["route"] == Route.CHECKOUT

    @pytest.mark.parametrize(
        "text",
        [
            "how long does delivery take",
            "do you offer free postage",
            "can I return a sale item",
            "do you price match",
        ],
    )
    def test_a_question_about_delivery_is_still_a_policy_question(self, graph, text):
        """The reorder must not swallow the topic it now sits above."""
        result = _turn(graph, text, f"topic-{abs(hash(text))}")
        assert result["route"] == Route.POLICY_QUESTION


# ===========================================================================
# The three regressions
# ===========================================================================


class TestRefineMerge:
    def test_refine_carries_the_previous_intent(self, graph):
        """The bug: "something cheaper, in blue" returned only colour=blue,
        so the jacket, budget, waterproof, winter and hiking all vanished and
        the search returned a merino neck gaiter."""
        thread = "refine-1"
        first = _turn(graph, "a waterproof jacket under £100 for winter hiking", thread)
        assert first["intent"].item_type == "jacket"

        second = _turn(graph, "something cheaper, in blue", thread, first=False)
        intent = second["intent"]
        assert second["route"] == Route.REFINE
        assert intent.colour == "blue", "the new constraint was applied"
        assert intent.item_type == "jacket", "the old ones survived"
        assert intent.category == "jackets"
        assert intent.max_price == 100.0
        assert "waterproof" in intent.must_have
        assert intent.season == "winter"
        assert intent.activity == "hiking"
        assert all(
            catalog.get_product(c.product_id).category == "jackets"
            for c in second["candidates"]
        )

    def test_refine_never_raises_the_budget(self, graph):
        """"Cheaper" never means "spend more"."""
        thread = "refine-2"
        _turn(graph, "waterproof jacket under £70 for winter hiking", thread)
        raised = _turn(graph, "what about under £150", thread, first=False)
        assert raised["route"] == Route.REFINE
        assert raised["intent"].max_price == 70.0

    def test_refine_lowers_the_budget(self, graph):
        thread = "refine-3"
        _turn(graph, "waterproof jacket under £70 for winter hiking", thread)
        lowered = _turn(graph, "what about under £50", thread, first=False)
        assert lowered["intent"].max_price == 50.0

    def test_a_new_search_may_set_any_budget(self, graph):
        """Only a refine is constrained; a fresh search starts over."""
        thread = "refine-4"
        _turn(graph, "waterproof jacket under £70 for winter hiking", thread)
        fresh = _turn(graph, "show me jackets under £150", thread, first=False)
        assert fresh["route"] == Route.FIND_AND_RECOMMEND
        assert fresh["intent"].max_price == 150.0


class TestProductQuestion:
    def test_does_not_apply_constraints(self, graph):
        """The bug: "breathable" parsed as a *required* feature, so answering
        about a jacket that is not breathable was rejected as recommending an
        unsuitable product. They were asking, not requiring."""
        result = _turn(graph, "is P-007 breathable?", "pq-1")
        assert result["route"] == Route.PRODUCT_QUESTION
        assert [c.product_id for c in result["candidates"]] == ["P-007"]
        assert "breathable" not in catalog.get_product("P-007").features
        assert not result["recommendation"].fallback_used
        assert "P-007" in result["recommendation"].product_ids

    @pytest.mark.parametrize(
        "route", [Route.PRODUCT_QUESTION, Route.POLICY_QUESTION, Route.OUT_OF_SCOPE]
    )
    def test_no_filters_on_non_recommending_routes(self, route):
        state = initial_state("s", "x")
        state["route"] = route
        state["intent"] = Intent(must_have=["breathable"], max_price=10.0)
        assert _effective_filters(state) is None

    def test_filters_follow_the_relaxation(self, vector_indexes):
        """The other half of the same bug: checking a relaxed result against
        the original constraints rejects what retrieval legitimately found."""
        state = initial_state("s", "a waterproof climbing jacket under £70")
        state["intent"] = Intent(category="jackets", max_price=70.0,
                                 must_have=["waterproof"], season="winter",
                                 activity="climbing")
        state["route"] = Route.FIND_AND_RECOMMEND
        state.update(discovery_node(state))

        assert state["relaxation"].dropped == ["activity"]
        filters = _effective_filters(state)
        assert filters.activity is None, "the relaxed constraint is dropped"
        assert filters.max_price_pence == 7000, "the budget is not"


class TestReducers:
    def test_trace_accumulates_across_nodes(self, graph):
        """operator.add, proven where it actually runs."""
        result = _turn(graph, "waterproof jacket under £100 for winter hiking", "red-1")
        agents = {e.agent for e in result["trace"]}
        assert agents == {
            "orchestrator", "discovery", "comparison", "policy", "assemble"
        }
        assert len(result["trace"]) >= 10

    def test_messages_accumulate(self, graph):
        thread = "red-2"
        first = _turn(graph, "waterproof jacket under £100", thread)
        assert len(first["messages"]) == 2
        second = _turn(graph, "something cheaper", thread, first=False)
        assert len(second["messages"]) == 4

    def test_turn_reset_spares_the_conversation(self):
        reset = turn_reset()
        for key in ("cart", "purchase_intent", "approvals", "trace", "messages"):
            assert key not in reset, f"{key} must survive a new turn"
        for key in ("candidates", "recommendation", "near_misses"):
            assert key in reset, f"{key} belongs to one turn only"


# ===========================================================================
# Conversations
# ===========================================================================


class TestComparison:
    """Optional feature, so it fails proportionately: unusable output is
    dropped rather than shown, and a stylistic lapse is kept and noted."""

    def test_ranks_the_candidates(self, graph):
        result = _turn(graph, "waterproof jacket under £100 for winter hiking", "cmp-1")
        comparison = result["comparison"]
        assert comparison is not None
        assert [i.rank for i in comparison.items] == [1, 2, 3]
        allowed = {c.product_id for c in result["candidates"]}
        assert all(i.product_id in allowed for i in comparison.items)

    def test_every_item_has_a_trade_off(self, graph):
        """A comparison where everything is excellent is a brochure."""
        result = _turn(graph, "waterproof jacket under £100 for winter hiking", "cmp-2")
        for item in result["comparison"].items:
            assert item.trade_offs, f"{item.product_id} has no downside"
            assert item.strengths

    def test_market_check_is_attached_and_labelled(self, graph):
        result = _turn(graph, "waterproof jacket under £100 for winter hiking", "cmp-3")
        market = result["market_check"]
        assert market is not None
        assert market.position in ("below", "within", "above")
        assert market.label == "Illustrative sample, not live data"

    def test_comparison_reaches_the_final_answer(self, graph):
        """Ranking nobody reads is wasted work."""
        result = _turn(graph, "waterproof jacket under £100 for winter hiking", "cmp-4")
        findings = build_findings(result)
        assert "compared_1:" in findings
        assert "trade-offs" in findings
        assert "market_check:" in findings

    def test_invented_id_is_a_hard_failure(self):
        from app.graph.nodes.comparison import _check
        from app.schemas import Comparison, ComparisonItem

        bad = Comparison(
            items=[ComparisonItem(product_id="P-999", rank=1,
                                  strengths=["x"], trade_offs=["y"])],
            summary="[P-999] wins.",
        )
        hard, _ = _check(bad, {"P-001", "P-002"})
        assert hard and "P-999" in hard[0]

    def test_price_in_a_comparison_is_a_hard_failure(self):
        """Assemble renders prices; a figure written here can be stale."""
        from app.graph.nodes.comparison import _check
        from app.schemas import Comparison, ComparisonItem

        priced = Comparison(
            items=[ComparisonItem(product_id="P-002", rank=1,
                                  strengths=["good value at £89.99"],
                                  trade_offs=["heavy"])],
            summary="[P-002] wins.",
        )
        hard, _ = _check(priced, {"P-002"})
        assert hard and "price" in hard[0]

    def test_missing_trade_off_is_soft(self):
        """Dropping a useful comparison over a stylistic lapse is worse than
        keeping it and noting the lapse."""
        from app.graph.nodes.comparison import _check
        from app.schemas import Comparison, ComparisonItem

        weak = Comparison(
            items=[ComparisonItem(product_id="P-002", rank=1,
                                  strengths=["light"], trade_offs=[])],
            summary="[P-002] wins.",
        )
        hard, soft = _check(weak, {"P-002"})
        assert hard == []
        assert soft and "no trade-off" in soft[0]

    def test_single_candidate_skips_the_model(self, vector_indexes):
        """One survivor is not a comparison - there is nothing to weigh."""
        from app.graph.nodes.comparison import comparison_node

        state = initial_state("s", "a waterproof climbing jacket under £70")
        state["intent"] = Intent(category="jackets", max_price=70.0,
                                 must_have=["waterproof"], season="winter",
                                 activity="climbing")
        state["route"] = Route.FIND_AND_RECOMMEND
        state.update(discovery_node(state))
        assert len(state["candidates"]) == 1

        result = comparison_node(state)
        assert result["comparison"] is None
        assert result["market_check"] is not None, "still worth the price check"

    def test_refine_does_not_compare(self, graph):
        """A refine narrows an existing search; a fresh ranking is noise."""
        thread = "cmp-5"
        _turn(graph, "waterproof jacket under £100 for winter hiking", thread)
        refined = _turn(graph, "something cheaper, in blue", thread, first=False)
        assert refined["route"] == Route.REFINE
        assert "comparison" not in {e.agent for e in refined["trace"][-6:]}


class TestConversations:
    def test_thread_remembers_between_turns(self, graph):
        thread = "mem-1"
        _turn(graph, "waterproof jacket under £100 for winter hiking", thread)
        snapshot = graph.get_state(thread_config(thread))
        assert [c.product_id for c in snapshot.values["candidates"]] == [
            "P-002", "P-003", "P-001"
        ]
        assert type(snapshot.values["intent"]).__name__ == "Intent"
        assert type(snapshot.values["cart"]).__name__ == "Cart"

    def test_threads_do_not_leak(self, graph):
        a = _turn(graph, "hiking boots under £100", "iso-a")
        b = _turn(graph, "a merino beanie", "iso-b")
        assert {c.product_id for c in a["candidates"]} != {
            c.product_id for c in b["candidates"]
        }
        assert all(
            catalog.get_product(c.product_id).category == "footwear"
            for c in a["candidates"]
        )


# ===========================================================================
# Failing safely
# ===========================================================================


class TestFailingSafely:
    def test_unparseable_turn_asks_rather_than_acts(self, graph):
        """A clarification is never the wrong answer; guessing a search and
        spending on it can be."""
        with behaving_as(StubBehaviour.MALFORMED_STRUCTURED):
            result = _turn(graph, "asdfgh qwerty", "fail-1")
        assert result["route"] == Route.OUT_OF_SCOPE
        assert result["error"]
        assert result["intent"].model_dump(exclude_defaults=True) == {}

    def test_out_of_scope_refusal_differs_from_clarification(self, graph):
        """Same route, told apart by whether an error is set."""
        refusal = _turn(graph, "write me a poem about mountains", "fail-2")
        assert refusal["route"] == Route.OUT_OF_SCOPE
        assert not refusal.get("error")

        with behaving_as(StubBehaviour.MALFORMED_STRUCTURED):
            confused = _turn(graph, "zzzz", "fail-3")
        assert confused["route"] == Route.OUT_OF_SCOPE
        assert confused["error"]
        assert refusal["recommendation"].text != confused["recommendation"].text

    def test_invented_citation_falls_back(self, graph):
        with behaving_as(StubBehaviour.INVENT_PRODUCT):
            result = _turn(graph, "waterproof jacket under £100 for winter hiking", "fail-4")
        recommendation = result["recommendation"]
        assert recommendation.fallback_used
        assert recommendation.sources == []
        assert "P-999" not in recommendation.text


# ===========================================================================
# Node helpers
# ===========================================================================


class TestNodeHelpers:
    def test_query_composes_from_intent_and_raw_words(self):
        intent = Intent(item_type="jacket", must_have=["waterproof"],
                        season="winter", activity="hiking")
        query = build_query(intent, "keeps the rain off on the hills")
        for token in ("waterproof", "jacket", "hiking", "winter", "rain"):
            assert token in query

    def test_query_falls_back_to_raw_words(self):
        assert build_query(Intent(), "something for fastpacking") == (
            "something for fastpacking"
        )

    def test_findings_never_contain_a_catalogue_price(self, vector_indexes):
        """It would be rejected as a literal anyway, and writing it there is
        an attempt to talk the checker out of the placeholder rule."""
        state = initial_state("s", "waterproof jacket under £100 for winter hiking")
        state.update(orchestrator_node(state))
        state.update(discovery_node(state))
        findings = build_findings(state)

        from app.rag import grounding as G
        catalogue = {str(p.price_pence) for p in catalog.all_products()}
        written = [
            f for f in G.LITERAL_PRICE.findall(findings)
            if G._normalise_figure(f) in catalogue
        ]
        assert written == [], f"findings leaked catalogue prices: {written}"

    def test_positional_reference_resolves_against_previous_results(self):
        state = initial_state("s", "add the second one in size M")
        state["candidates"] = [
            RetrievedProduct(product_id=p, score=0.5, source_text="x")
            for p in ("P-002", "P-003", "P-001")
        ]
        result = orchestrator_node(state)
        assert result["referenced_product_ids"] == ["P-003"]

    def test_out_of_range_position_resolves_to_nothing(self):
        """"the seventh one" out of three results must not quietly return the
        first - "one" was an ordinal here once, and it did."""
        state = initial_state("s", "add the seventh one")
        state["candidates"] = [
            RetrievedProduct(product_id=p, score=0.5, source_text="x")
            for p in ("P-002", "P-003", "P-001")
        ]
        assert orchestrator_node(state)["referenced_product_ids"] == []
