"""Gate 1: nothing enters the cart without an explicit click.

Design rule 1 - humans decide, agents prepare - is the one guarantee this
project makes that cannot be recovered from if it is wrong. A hallucinated
product wastes someone's time; a purchase they did not authorise is a
different kind of problem.

The test that matters most here is
``test_resuming_does_not_create_a_second_mandate``. LangGraph re-executes a
node from the top when ``interrupt()`` resumes, so everything above the
interrupt runs twice. If the purchase intent were created there, one approval
would produce two mandates - and the failure is silent.
"""

from __future__ import annotations

import pytest
from langgraph.types import Command

from app.graph.build import ROUTE_ENTRY, build_graph, describe_graph, thread_config
from app.graph.nodes.cart import propose_lines
from app.graph.state import initial_state
from app.schemas import Route
from app.services import catalog, payment_sim

pytestmark = pytest.mark.slow

GOAL = "I need a waterproof jacket under £100 for winter hiking"


@pytest.fixture
def graph(vector_indexes):
    payment_sim.reset()
    yield build_graph()
    payment_sim.reset()


def _open_gate(graph, thread: str, session: str = "s_test", goal: str = GOAL):
    """Run a turn up to the gate and return (result, snapshot, payload)."""
    config = thread_config(thread)
    graph.invoke(initial_state(session, goal), config)
    snapshot = graph.get_state(config)
    payload = snapshot.interrupts[0].value if snapshot.interrupts else None
    return config, snapshot, payload


# ===========================================================================
# The pause
# ===========================================================================


class TestTheGateOpens:
    def test_a_recommendation_stops_before_the_cart(self, graph):
        _, snapshot, payload = _open_gate(graph, "open-1")
        assert snapshot.interrupts, "the graph did not pause"
        assert snapshot.next == ("cart",)
        assert payload["gate"] == 1
        assert payload["action"] == "approve_cart"

    def test_nothing_happens_before_the_click(self, graph):
        """The shopper has seen a card and clicked nothing."""
        _, snapshot, _ = _open_gate(graph, "open-2", session="s_quiet")
        assert snapshot.values["cart"].is_empty
        assert snapshot.values.get("purchase_intent") is None
        assert payment_sim.open_intent_for("s_quiet") is None
        assert not snapshot.values.get("approvals")

    def test_the_card_shows_enough_to_decide_on(self, graph):
        """Someone approving a purchase should not have to remember the
        conversation to know what they are approving."""
        _, _, payload = _open_gate(graph, "open-3")
        line = payload["lines"][0]
        for field in ("product_id", "name", "size", "colour", "qty",
                      "unit_price", "line_total", "sizes_available",
                      "colours_available"):
            assert field in line, field
        assert payload["cart_total_after"]
        assert line["unit_price"].startswith("£")

    def test_only_available_sizes_are_offered(self, graph):
        """P-002 has no stock in M, so M must not be offered as a choice."""
        _, _, payload = _open_gate(graph, "open-4")
        line = payload["lines"][0]
        product = catalog.get_product(line["product_id"])
        assert "M" not in line["sizes_available"]
        assert all(product.stock_for(s) > 0 for s in line["sizes_available"])

    @pytest.mark.parametrize(
        "text, route",
        [
            ("can I return the socks?", Route.POLICY_QUESTION),
            ("write me a poem about mountains", Route.OUT_OF_SCOPE),
            ("is P-007 breathable?", Route.PRODUCT_QUESTION),
        ],
    )
    def test_other_routes_never_open_a_gate(self, graph, text, route):
        """An approval card after "can I return the socks?" would be absurd."""
        config = thread_config(f"nogate-{abs(hash(text))}")
        result = graph.invoke(initial_state("s_other", text), config)
        assert result["route"] == route
        assert not graph.get_state(config).interrupts

    def test_cart_action_routes_straight_to_the_gate(self):
        assert ROUTE_ENTRY[Route.CART_ACTION.value] == "cart"
        assert describe_graph()["gates"]["gate 1"] == "cart"


# ===========================================================================
# The decisions
# ===========================================================================


class TestApprove:
    def test_lines_are_added_and_a_mandate_created(self, graph):
        config, _, _ = _open_gate(graph, "ok-1", session="s_ok")
        result = graph.invoke(Command(resume={"decision": "approve"}), config)

        assert len(result["cart"].lines) == 1
        assert result["purchase_intent"] is not None
        assert result["approvals"]["gate1"].decision == "approve"
        assert result["cart"].lines[0].source == "agent"

    def test_the_price_comes_from_the_catalogue(self, graph):
        """Not from the proposal, which was built before the shopper read it."""
        config, _, _ = _open_gate(graph, "ok-2")
        result = graph.invoke(Command(resume={"decision": "approve"}), config)
        line = result["cart"].lines[0]
        assert line.unit_price_pence == catalog.get_product(line.product_id).price_pence

    def test_the_mandate_matches_the_approved_total(self, graph):
        config, _, payload = _open_gate(graph, "ok-3", session="s_total")
        result = graph.invoke(Command(resume={"decision": "approve"}), config)
        assert result["purchase_intent"].max_amount_pence == result["cart"].total_pence

    def test_resuming_does_not_create_a_second_mandate(self, graph):
        """**The one that matters.**

        LangGraph re-executes the node from the top on resume, so everything
        above interrupt() runs twice. If the mandate were created there, one
        approval would authorise two - and nothing would report it.
        """
        config, _, _ = _open_gate(graph, "once-1", session="s_once")
        graph.invoke(Command(resume={"decision": "approve"}), config)

        mandates = [
            intent for intent in payment_sim._intents.values()
            if intent.session_id == "s_once"
        ]
        assert len(mandates) == 1, f"one approval produced {len(mandates)} mandates"

    def test_resuming_does_not_double_the_cart(self, graph):
        """The same hazard, applied to the lines themselves."""
        config, _, payload = _open_gate(graph, "once-2", session="s_once2")
        proposed_qty = payload["lines"][0]["qty"]
        result = graph.invoke(Command(resume={"decision": "approve"}), config)
        assert len(result["cart"].lines) == 1
        assert result["cart"].lines[0].qty == proposed_qty


class TestReject:
    def test_nothing_is_added(self, graph):
        config, _, _ = _open_gate(graph, "no-1", session="s_no")
        result = graph.invoke(Command(resume={"decision": "reject"}), config)

        assert result["cart"].is_empty
        assert result.get("purchase_intent") is None
        assert result["approvals"]["gate1"].decision == "reject"

    def test_an_open_mandate_is_voided(self, graph):
        """A rejection must not leave a spendable approval behind."""
        config, _, _ = _open_gate(graph, "no-2", session="s_void")
        graph.invoke(Command(resume={"decision": "approve"}), config)
        assert payment_sim.open_intent_for("s_void") is not None

        config2, _, _ = _open_gate(graph, "no-3", session="s_void")
        graph.invoke(Command(resume={"decision": "reject"}), config2)
        assert payment_sim.open_intent_for("s_void") is None

    def test_an_unrecognised_decision_is_treated_as_reject(self, graph):
        """Fail closed. An unexpected payload must not become a purchase."""
        config, _, _ = _open_gate(graph, "no-4", session="s_odd")
        result = graph.invoke(Command(resume={"decision": "maybe later"}), config)
        assert result["cart"].is_empty
        assert payment_sim.open_intent_for("s_odd") is None


class TestEdit:
    def test_size_and_quantity_are_applied(self, graph):
        config, _, payload = _open_gate(graph, "edit-1", session="s_edit")
        product_id = payload["lines"][0]["product_id"]
        result = graph.invoke(
            Command(resume={
                "decision": "edit",
                "lines": [{"product_id": product_id, "size": "XL", "qty": 2}],
            }),
            config,
        )
        line = result["cart"].lines[0]
        assert (line.size, line.qty) == ("XL", 2)
        assert result["approvals"]["gate1"].decision == "edit"
        assert result["purchase_intent"].max_amount_pence == result["cart"].total_pence

    def test_an_edit_cannot_change_the_product(self, graph):
        """Only size, colour and quantity are taken from the payload."""
        config, _, payload = _open_gate(graph, "edit-2")
        product_id = payload["lines"][0]["product_id"]
        result = graph.invoke(
            Command(resume={
                "decision": "edit",
                "lines": [{"product_id": "P-009", "size": "L", "qty": 1}],
            }),
            config,
        )
        assert result["cart"].lines[0].product_id == product_id

    def test_an_edit_cannot_change_the_price(self, graph):
        config, _, payload = _open_gate(graph, "edit-3")
        product_id = payload["lines"][0]["product_id"]
        result = graph.invoke(
            Command(resume={
                "decision": "edit",
                "lines": [{"product_id": product_id, "size": "L", "qty": 1,
                           "unit_price_pence": 1}],
            }),
            config,
        )
        line = result["cart"].lines[0]
        assert line.unit_price_pence == catalog.get_product(product_id).price_pence

    def test_an_impossible_edit_reopens_the_gate(self, graph):
        """P-002 has no stock in M. The shopper picks again rather than the
        turn failing underneath them."""
        config, _, payload = _open_gate(graph, "edit-4", session="s_retry")
        product_id = payload["lines"][0]["product_id"]
        graph.invoke(
            Command(resume={
                "decision": "edit",
                "lines": [{"product_id": product_id, "size": "M", "qty": 1}],
            }),
            config,
        )
        snapshot = graph.get_state(config)
        assert snapshot.interrupts, "the gate should still be open"
        assert "out of stock in size M" in snapshot.interrupts[0].value["problem"]
        assert payment_sim.open_intent_for("s_retry") is None

    def test_the_shopper_can_recover_from_a_bad_edit(self, graph):
        config, _, payload = _open_gate(graph, "edit-5")
        product_id = payload["lines"][0]["product_id"]
        graph.invoke(
            Command(resume={"decision": "edit",
                            "lines": [{"product_id": product_id, "size": "M", "qty": 1}]}),
            config,
        )
        result = graph.invoke(
            Command(resume={"decision": "edit",
                            "lines": [{"product_id": product_id, "size": "S", "qty": 1}]}),
            config,
        )
        assert result["cart"].lines[0].size == "S"

    def test_rejecting_after_a_failed_edit_adds_nothing(self, graph):
        config, _, payload = _open_gate(graph, "edit-6", session="s_giveup")
        product_id = payload["lines"][0]["product_id"]
        graph.invoke(
            Command(resume={"decision": "edit",
                            "lines": [{"product_id": product_id, "size": "M", "qty": 1}]}),
            config,
        )
        result = graph.invoke(Command(resume={"decision": "reject"}), config)
        assert result["cart"].is_empty
        assert payment_sim.open_intent_for("s_giveup") is None


# ===========================================================================
# The proposal itself
# ===========================================================================


class TestProposal:
    def test_proposing_is_pure(self, vector_indexes):
        """It runs twice, so it must be free of side effects and stable."""
        from app.graph.nodes.discovery import discovery_node
        from app.graph.nodes.orchestrator import orchestrator_node

        payment_sim.reset()
        state = initial_state("s_pure", GOAL)
        state.update(orchestrator_node(state))
        state.update(discovery_node(state))

        first = propose_lines(state)
        second = propose_lines(state)

        assert [(l.product_id, l.size, l.colour, l.qty) for l in first] == \
               [(l.product_id, l.size, l.colour, l.qty) for l in second]
        assert state["cart"].is_empty
        assert payment_sim.open_intent_for("s_pure") is None

    def test_an_in_stock_size_is_proposed(self, vector_indexes):
        from app.graph.nodes.discovery import discovery_node
        from app.graph.nodes.orchestrator import orchestrator_node

        state = initial_state("s_size", GOAL)
        state.update(orchestrator_node(state))
        state.update(discovery_node(state))
        for line in propose_lines(state):
            assert catalog.get_product(line.product_id).stock_for(line.size) > 0

    def test_nothing_to_propose_is_handled(self, vector_indexes):
        from app.graph.nodes.cart import cart_node

        state = initial_state("s_none", "x")
        state["candidates"] = []
        state["referenced_product_ids"] = []
        result = cart_node(state)
        assert result["proposed_cart"] == []
        assert "cart" not in result
