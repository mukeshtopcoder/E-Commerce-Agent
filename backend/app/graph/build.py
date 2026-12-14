"""The agent graph: nodes, edges, checkpointer.

Small file, high leverage. The routing table below is the control flow of the
whole assistant, and it is deliberately declarative - which node follows which,
per route - rather than scattered through the nodes themselves. Agents never
call each other; the orchestrator decides, and this is where that decision
turns into movement.

----------------------------------------------------------------------------
What is wired, and what is not yet
----------------------------------------------------------------------------
Five nodes exist: orchestrator, discovery, comparison, policy, assemble.
Two do not:

* **cart / Gate 1** (step 33) - cart_action currently falls through to
  assemble, so the route resolves to an answer rather than an error.
* **checkout / Gate 2** (step 39) - same.

Those routes produce a sensible reply today and the right behaviour later.
This file is expected to be edited twice more; a graph that grows with
its nodes is not a smell.

----------------------------------------------------------------------------
Why a checkpointer is here before any gate exists
----------------------------------------------------------------------------
``interrupt()`` requires a checkpointer and a ``thread_id``, and fails at
runtime rather than at build time without them. Wiring InMemorySaver now
means the gates at steps 33 and 39 drop into a graph that already persists
state, instead of debugging two things at once.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph

from app import schemas
from app.config import settings
from app.graph.nodes.assemble import assemble_node
from app.graph.nodes.comparison import comparison_node
from app.graph.nodes.discovery import discovery_node
from app.graph.nodes.orchestrator import orchestrator_node, route_from_state
from app.graph.nodes.policy import policy_node
from app.graph.state import ShopState
from app.schemas import Route

ORCHESTRATOR = "orchestrator"
DISCOVERY = "discovery"
COMPARISON = "comparison"
POLICY = "policy"
ASSEMBLE = "assemble"

#: Where each route goes first. Every Route must appear - a missing key is a
#: KeyError at runtime inside LangGraph, which is a poor place to learn that
#: a route was added without a destination.
ROUTE_ENTRY: dict[str, str] = {
    Route.FIND_AND_RECOMMEND.value: DISCOVERY,
    Route.REFINE.value: DISCOVERY,
    Route.PRODUCT_QUESTION.value: DISCOVERY,
    Route.POLICY_QUESTION.value: POLICY,
    # Until step 33 and step 39 these resolve to an answer rather than an
    # error. The capability is missing; the graph is not broken.
    Route.CART_ACTION.value: ASSEMBLE,
    Route.CHECKOUT.value: ASSEMBLE,
    Route.OUT_OF_SCOPE.value: ASSEMBLE,
}


def _after_discovery(state: ShopState) -> str:
    """A full recommendation is compared and then policy-checked.

    A refine or a product question goes straight to the answer: the shopper
    is narrowing a search or asking a specification, and neither a ranked
    comparison nor a returns paragraph is what they asked for.
    """
    route = state.get("route")
    return COMPARISON if route == Route.FIND_AND_RECOMMEND else ASSEMBLE


#: Our own types that get written into checkpoints. LangGraph warns on
#: deserialising anything not on its allowlist and says it will refuse
#: outright in a future release - so a pinned version works today and a
#: dependency bump would break resume, which is the worst time to find out.
#: Listing them is cheap and makes the dependency explicit.
_CHECKPOINTED_TYPES = (
    schemas.Approval,
    schemas.Cart,
    schemas.CartLine,
    schemas.Comparison,
    schemas.ComparisonItem,
    schemas.DeliveryOption,
    schemas.Intent,
    schemas.MarketCheck,
    schemas.MarketPrice,
    schemas.NearMiss,
    schemas.Order,
    schemas.OrderSummary,
    schemas.Payment,
    schemas.PolicyAnswer,
    schemas.PurchaseIntent,
    schemas.Recommendation,
    schemas.RelaxationNote,
    schemas.RetrievedPolicy,
    schemas.RetrievedProduct,
    schemas.Route,
    schemas.Source,
    schemas.TraceEvent,
)


def make_checkpointer() -> InMemorySaver:
    """An InMemorySaver with this project's types explicitly allowlisted.

    The allowlist goes through the constructor, not ``with_msgpack_allowlist``:
    the default is the sentinel ``True`` meaning "allow anything but warn",
    and that method short-circuits when the base is already maximally
    permissive, so it silently does nothing.

    Passing an explicit tuple does not lock out LangChain's own message types
    - those are on a built-in list - it only replaces the permissive default
    with a stated one.
    """
    serde = JsonPlusSerializer(allowed_msgpack_modules=_CHECKPOINTED_TYPES)
    return InMemorySaver(serde=serde)


def build_graph(checkpointer: Any | None = None):
    """Wire and compile the graph.

    Args:
        checkpointer: Override for tests that want isolation. Defaults to a
            fresh InMemorySaver with the project's types allowlisted.
    """
    graph = StateGraph(ShopState)

    graph.add_node(ORCHESTRATOR, orchestrator_node)
    graph.add_node(DISCOVERY, discovery_node)
    graph.add_node(COMPARISON, comparison_node)
    graph.add_node(POLICY, policy_node)
    graph.add_node(ASSEMBLE, assemble_node)

    graph.add_edge(START, ORCHESTRATOR)
    graph.add_conditional_edges(ORCHESTRATOR, route_from_state, ROUTE_ENTRY)
    graph.add_conditional_edges(
        DISCOVERY, _after_discovery, {COMPARISON: COMPARISON, ASSEMBLE: ASSEMBLE}
    )
    graph.add_edge(COMPARISON, POLICY)
    graph.add_edge(POLICY, ASSEMBLE)
    graph.add_edge(ASSEMBLE, END)

    return graph.compile(checkpointer=checkpointer or make_checkpointer())


@lru_cache(maxsize=1)
def get_graph():
    """The compiled graph for this process.

    Cached because the checkpointer holds every paused conversation: building
    a second graph would give it a second, empty memory, and a gate opened on
    one would be invisible to the other.
    """
    return build_graph()


def reset_graph() -> None:
    """Drop the compiled graph and every checkpoint with it. Tests only."""
    get_graph.cache_clear()


def thread_config(thread_id: str) -> dict[str, Any]:
    """The config every graph call needs.

    ``thread_id`` is what lets a paused run be resumed, so it is not optional
    the moment a gate exists. ``recursion_limit`` is the runaway guard from
    the design: a run wanting more than this many node steps is malfunctioning
    rather than thorough.
    """
    return {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": settings.MAX_NODE_STEPS_PER_RUN,
    }


def describe_graph() -> dict[str, Any]:
    """Shape of the graph, for /api/health and for the trace panel."""
    return {
        "nodes": [ORCHESTRATOR, DISCOVERY, COMPARISON, POLICY, ASSEMBLE],
        "routes": dict(ROUTE_ENTRY),
        "pending_nodes": {
            "cart (gate 1)": "step 33",
            "checkout (gate 2)": "step 39",
        },
        "checkpointer": "InMemorySaver",
        "max_node_steps": settings.MAX_NODE_STEPS_PER_RUN,
    }
