"""Product Discovery: find what the shopper asked for.

Thin on purpose. The hard constraints live in ``services/catalog.py`` and the
ranking lives in ``rag/retrieve.py``; this node translates graph state into a
retrieval call and the result back into graph state.

----------------------------------------------------------------------------
No model call here, and why
----------------------------------------------------------------------------
The high-level design gives Discovery a Haiku "query rewrite" step. This
implementation builds the query in code instead.

The reasoning: the ``Intent`` already *is* the rewrite. The orchestrator has
turned "I need something to keep me dry on the hills in January" into
``item_type=jacket, must_have=[waterproof], season=winter``, and composing
those fields gives "waterproof jacket for winter hiking" - the exact query
the retrieval measurements were taken against. A second model call to restate
structured fields as prose adds a round trip to every search turn, against a
15-second end-to-end target, and puts variance into the one part of retrieval
that is currently deterministic.

The shopper's own words are appended to the composed query rather than
discarded, so vocabulary the Intent cannot express - "fastpacking", "keeps
the rain off" - still reaches the embedding.

If the rewrite is wanted later it belongs here, behind the same ``structured``
call the other nodes use, and nothing else needs to change.
"""

from __future__ import annotations

import time

from app.graph.state import ShopState, trace_done, trace_start, trace_tool
from app.rag import retrieve
from app.schemas import Intent, Route
from app.services import catalog
from app.services.catalog import ProductFilters

AGENT = "discovery"


# ===========================================================================
# Query construction
# ===========================================================================


def build_query(intent: Intent | None, shopper_text: str = "") -> str:
    """Compose a search query from the structured intent plus the raw words.

    Reads as natural language because that is what the embedding model was
    trained on: "waterproof breathable jacket for hiking in winter" embeds
    far closer to a product description than a field dump would.
    """
    parts: list[str] = []

    if intent is not None:
        parts.extend(intent.must_have)
        if intent.colour:
            parts.append(intent.colour)
        if intent.item_type:
            parts.append(intent.item_type)
        elif intent.category:
            parts.append(intent.category)
        if intent.activity:
            parts.append(f"for {intent.activity}")
        if intent.season:
            parts.append(f"in {intent.season}")

    composed = " ".join(parts).strip()
    shopper_text = (shopper_text or "").strip()

    if composed and shopper_text:
        return f"{composed}. {shopper_text}"
    return composed or shopper_text


def _last_human_text(state: ShopState) -> str:
    for message in reversed(state.get("messages") or []):
        if message.type == "human":
            content = message.content
            return content if isinstance(content, str) else " ".join(map(str, content))
    return ""


# ===========================================================================
# The node
# ===========================================================================


def discovery_node(state: ShopState) -> dict:
    """Populate ``candidates`` for this turn.

    Two modes:

    * ``product_question`` - the shopper named products, so fetch exactly
      those. There is nothing to search for; searching would risk answering
      about a different item than the one they asked about.
    * everything else - filter, relax if needed, then rank.
    """
    started = time.perf_counter()
    route = state.get("route")
    intent = state.get("intent")
    referenced = state.get("referenced_product_ids") or []

    # --- by id ------------------------------------------------------------
    if route == Route.PRODUCT_QUESTION and referenced:
        found = retrieve.get_products_by_id(referenced)
        elapsed = int((time.perf_counter() - started) * 1000)
        names = ", ".join(
            f"{r.product_id} {catalog.get_product(r.product_id).name}" for r in found
        )
        return {
            "candidates": found,
            "relaxation": None,
            "near_misses": [],
            "off_catalogue": False,
            "trace": [
                trace_start(AGENT, "look up product"),
                trace_tool(AGENT, "get_product", f"ids: {', '.join(referenced)}"),
                trace_done(
                    AGENT,
                    "look up product",
                    names or "none of those ids exist",
                    elapsed,
                ),
            ],
        }

    # --- by search --------------------------------------------------------
    filters = ProductFilters.from_intent(intent) if intent else ProductFilters()
    query = build_query(intent, _last_human_text(state))

    result = retrieve.search_products(query, filters)
    elapsed = int((time.perf_counter() - started) * 1000)

    trace = [
        trace_start(AGENT, "search catalogue"),
        trace_tool(AGENT, "search_products", f"{filters.describe()} | query: {query!r}"),
    ]

    if result.relaxation is not None:
        trace.append(
            trace_tool(
                AGENT,
                "relax filters",
                "dropped " + ", ".join(result.relaxation.dropped) + "; budget unchanged",
            )
        )

    if result.off_catalogue:
        detail = "nothing of that kind is in the catalogue"
    elif result.is_empty:
        closest = result.near_misses[0] if result.near_misses else None
        detail = (
            f"nothing matched; closest was {closest.product_id} ({closest.reason})"
            if closest
            else "nothing matched, and nothing came close"
        )
    else:
        detail = (
            f"{len(result.results)} of {result.considered} allowed products"
            f" - top: {result.results[0].product_id}"
        )

    trace.append(trace_done(AGENT, "search catalogue", detail, elapsed))

    return {
        "candidates": result.results,
        "relaxation": result.relaxation,
        "near_misses": result.near_misses,
        "off_catalogue": result.off_catalogue,
        "trace": trace,
    }
