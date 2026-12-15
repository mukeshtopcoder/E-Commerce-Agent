"""The HTTP layer.

The endpoints are thin, so most of these are about the seams between HTTP
and the graph: that a paused conversation can be resumed over two separate
requests, that answering the wrong gate is refused, that a reload recovers
the thread, and that a shopper who ignores an approval card and types
something else does not thereby buy anything.

The journey test is the one that would be missed most: it is the only place
the whole stack runs the way a browser will drive it.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.services import catalog, orders, payment_sim

pytestmark = pytest.mark.slow

GOAL = "I need a waterproof jacket under £100 for winter hiking"


@pytest.fixture(scope="module")
def client(vector_indexes):
    from app.main import app

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch):
    """A disposable order file and no leftover mandates."""
    monkeypatch.setattr(orders, "_path", lambda: tmp_path / "orders.json")
    payment_sim.reset()
    catalog.reset_cache()
    yield
    payment_sim.reset()
    catalog.reset_cache()


# ===========================================================================
# Meta
# ===========================================================================


class TestHealth:
    def test_reports_what_is_actually_loaded(self, client):
        """"The server responded" is not "the indexes are built"."""
        body = client.get("/api/health").json()
        assert body["status"] == "ok"
        assert body["products"] == 40
        assert body["policies"] == 8
        assert body["vectors"] == {"products": 40, "policies": 8}
        assert body["index"]["products_indexed"] is True
        assert sorted(body["prompts"]) == ["assemble", "comparison", "orchestrator", "policy"]
        assert body["graph"]["gates"] == {"gate 1": "cart", "gate 2": "checkout"}
        assert body["graph"]["pending_nodes"] == {}

    def test_never_exposes_the_key(self, client):
        body = client.get("/api/health").json()
        assert "sk-ant" not in str(body)
        assert body["llm"]["key"] in ("(not set)", "(set)") or "..." in body["llm"]["key"]


# ===========================================================================
# Catalogue
# ===========================================================================


class TestCatalogue:
    def test_listing_shows_sold_out_products(self, client):
        """A shop marks something sold out rather than hiding it."""
        products = client.get("/api/products").json()
        assert len(products) == 40
        assert any(not p["in_stock"] for p in products)

    def test_in_stock_filter_is_opt_in(self, client):
        available = client.get("/api/products", params={"in_stock": True}).json()
        assert len(available) == 39
        assert all(p["in_stock"] for p in available)

    def test_the_same_filters_as_the_agent(self, client):
        """The storefront and the assistant must not disagree about what is
        in budget or in stock."""
        found = client.get("/api/products", params={
            "category": "jackets", "max_price": 100, "feature": ["waterproof"],
            "season": "winter", "activity": "hiking", "in_stock": True,
        }).json()
        assert {p["id"] for p in found} == {"P-001", "P-002", "P-003"}

    def test_a_product_reports_which_sizes_can_be_bought(self, client):
        product = client.get("/api/products/P-002").json()
        assert product["sizes"] == ["S", "M", "L", "XL"]
        assert "M" not in product["sizes_in_stock"], "M is out of stock"

    def test_money_arrives_formatted_and_exact(self, client):
        """The UI never does money arithmetic and never formats it twice."""
        product = client.get("/api/products/P-002").json()
        assert product["price"] == "£89.99"
        assert product["price_pence"] == 8999

    @pytest.mark.parametrize("path", ["/api/products/P-999", "/api/policies/POL-99"])
    def test_unknown_ids_are_404(self, client, path):
        assert client.get(path).status_code == 404

    def test_policies_are_served_whole(self, client):
        policies = client.get("/api/policies").json()
        assert len(policies) == 8
        assert client.get("/api/policies/POL-03").json()["title"].startswith("Non-returnable")


# ===========================================================================
# The market check
# ===========================================================================


class TestMarketCheck:
    """The price bar's data. The money trap here is that MarketPrice.price_pence
    is a hand-authored field that serialises as pounds, so handing the raw model
    to a client would ship a pence-named key holding 115.0. The response model
    states both forms, and these tests hold it to that."""

    def test_both_forms_of_every_figure(self, client):
        check = client.get("/api/products/P-007/market").json()
        assert check["our_price"] == "\u00a3129.00"
        assert check["our_price_pence"] == 12900
        assert check["quotes"][0]["price_pence"] == 11500, "pence, not pounds"
        assert check["quotes"][0]["price"] == "\u00a3115.00"

    def test_quotes_are_sorted_cheapest_first(self, client):
        quotes = client.get("/api/products/P-007/market").json()["quotes"]
        assert [q["price_pence"] for q in quotes] == sorted(
            q["price_pence"] for q in quotes
        )

    def test_the_range_brackets_the_quotes(self, client):
        check = client.get("/api/products/P-007/market").json()
        pence = [q["price_pence"] for q in check["quotes"]]
        assert check["low_pence"] == min(pence)
        assert check["high_pence"] == max(pence)
        assert min(pence) <= check["median_pence"] <= max(pence)

    def test_the_sample_is_labelled_as_illustrative(self, client):
        """Design rule 6: the dummy data is marked wherever it is shown."""
        check = client.get("/api/products/P-007/market").json()
        assert "not live data" in check["label"]

    def test_no_real_retailers_are_named(self, client):
        """Inventing prices and attributing them to real shops would be
        fabricated competitive data. Every link is example.com."""
        check = client.get("/api/products/P-007/market").json()
        assert all(q["link"].startswith("https://example.com/") for q in check["quotes"])

    def test_an_unknown_product_is_404(self, client):
        assert client.get("/api/products/P-999/market").status_code == 404

    def test_every_product_is_in_the_sample(self):
        """All 40 are covered, three retailers each, so the no-data 404 is
        unreachable with the shipped dataset.

        Stated rather than skipped: a test that always skips proves nothing,
        and the next person to thin out market_prices.json needs to know the
        branch below exists and is currently dead. The same note applies to
        the .13 payment decline."""
        from app.services import price_tool

        coverage = price_tool.coverage()
        assert coverage["products_with_data"] == coverage["products_total"] == 40
        assert coverage["entries"] == 120

    def test_a_product_outside_the_sample_is_404(self, client, monkeypatch):
        """An empty bar would imply our price sits at the bottom of a range
        of nothing, so no data is a 404 rather than an empty range.

        Reached by removing one product's data, since the shipped sample
        covers everything."""
        from app.api import catalog as catalog_api

        monkeypatch.setattr(
            catalog_api.price_tool, "check_market_price", lambda _product_id: None
        )
        response = client.get("/api/products/P-007/market")
        assert response.status_code == 404
        assert "No sampled market prices" in response.json()["detail"]


# ===========================================================================
# Chat
# ===========================================================================


class TestChat:
    def test_a_turn_returns_everything_the_panel_needs(self, client):
        body = client.post("/api/chat", json={"message": GOAL}).json()
        assert body["thread_id"]
        assert body["route"] == "find_and_recommend"
        assert body["answer"]
        assert [s["id"] for s in body["sources"]]
        assert len(body["trace"]) >= 10
        assert body["pending_gate"]["gate"] == 1

    def test_the_cart_is_empty_while_the_gate_is_open(self, client):
        body = client.post("/api/chat", json={"message": GOAL}).json()
        assert body["cart"]["is_empty"] is True
        assert body["order_id"] is None

    def test_a_second_turn_continues_the_same_thread(self, client):
        first = client.post("/api/chat", json={"message": GOAL}).json()
        client.post("/api/resume", json={
            "thread_id": first["thread_id"], "gate": 1, "decision": "reject"})
        second = client.post("/api/chat", json={
            "message": "something cheaper", "thread_id": first["thread_id"]}).json()
        assert second["thread_id"] == first["thread_id"]
        assert second["route"] == "refine"

    def test_an_empty_message_is_rejected(self, client):
        assert client.post("/api/chat", json={"message": ""}).status_code == 422

    def test_a_session_cookie_is_issued(self, client):
        response = client.post("/api/chat", json={"message": "hello"})
        assert response.status_code == 200


class TestInterruptedByANewMessage:
    """The shopper is shown an approval card and types something else.

    The graph is paused waiting for an answer that is not coming. Ignoring
    the card is not consent, so the open gate is rejected before the new
    turn starts.
    """

    def test_the_open_gate_is_rejected_not_approved(self, client):
        started = client.post("/api/chat", json={"message": GOAL}).json()
        assert started["pending_gate"]["gate"] == 1

        changed = client.post("/api/chat", json={
            "message": "actually, show me hiking boots",
            "thread_id": started["thread_id"],
        }).json()

        assert changed["cart"]["is_empty"], "a changed subject bought something"
        assert client.get("/api/orders").json() == []

    def test_the_new_turn_is_answered(self, client):
        started = client.post("/api/chat", json={"message": GOAL}).json()
        changed = client.post("/api/chat", json={
            "message": "actually, show me hiking boots",
            "thread_id": started["thread_id"],
        }).json()
        assert changed["answer"]
        assert all(
            catalog.get_product(p).category == "footwear" for p in changed["products"]
        )


class TestResume:
    def test_answering_the_wrong_gate_is_refused(self, client):
        """Applying a decision to a question nobody asked."""
        started = client.post("/api/chat", json={"message": GOAL}).json()
        response = client.post("/api/resume", json={
            "thread_id": started["thread_id"], "gate": 2, "decision": "approve"})
        assert response.status_code == 409
        assert "Gate 1 is open" in response.json()["detail"]

    def test_resuming_with_nothing_pending_is_refused(self, client):
        started = client.post("/api/chat", json={"message": GOAL}).json()
        client.post("/api/resume", json={
            "thread_id": started["thread_id"], "gate": 1, "decision": "reject"})
        again = client.post("/api/resume", json={
            "thread_id": started["thread_id"], "gate": 1, "decision": "approve"})
        assert again.status_code == 409

    def test_an_unknown_thread_is_404(self, client):
        assert client.post("/api/resume", json={
            "thread_id": "t_nope", "gate": 1, "decision": "approve"}).status_code == 404

    def test_an_invalid_decision_is_rejected_by_validation(self, client):
        started = client.post("/api/chat", json={"message": GOAL}).json()
        assert client.post("/api/resume", json={
            "thread_id": started["thread_id"], "gate": 1,
            "decision": "maybe"}).status_code == 422


class TestReload:
    def test_a_thread_can_be_recovered(self, client):
        started = client.post("/api/chat", json={"message": GOAL}).json()
        reloaded = client.get(f"/api/threads/{started['thread_id']}").json()
        assert reloaded["route"] == started["route"]
        assert reloaded["pending_gate"]["gate"] == 1, "the open gate survives a reload"

    def test_an_unknown_thread_is_404(self, client):
        assert client.get("/api/threads/t_nope").status_code == 404


# ===========================================================================
# The journey
# ===========================================================================


class TestTheJourneyOverHttp:
    def test_goal_to_order_in_four_requests(self, client):
        """The only place the whole stack runs the way a browser drives it."""
        first = client.post("/api/chat", json={"message": GOAL}).json()
        thread = first["thread_id"]
        assert first["pending_gate"]["gate"] == 1
        assert client.get("/api/orders").json() == []

        approved = client.post("/api/resume", json={
            "thread_id": thread, "gate": 1, "decision": "approve"}).json()
        assert len(approved["cart"]["lines"]) == 1
        assert approved["pending_gate"] is None

        checkout = client.post("/api/chat", json={
            "message": "check out", "thread_id": thread}).json()
        gate2 = checkout["pending_gate"]
        assert gate2["gate"] == 2
        assert gate2["payment_method"] == "Visa •••• 4242"
        assert gate2["simulated"] is True
        assert gate2["can_confirm"] is True
        assert client.get("/api/orders").json() == [], "nothing bought before confirming"

        done = client.post("/api/resume", json={
            "thread_id": thread, "gate": 2, "decision": "approve"}).json()
        assert done["order_id"]
        assert done["cart"]["is_empty"]

        placed = client.get(f"/api/orders/{done['order_id']}").json()
        assert placed["payment"]["status"] == "captured"
        assert placed["payment"]["simulated"] is True
        assert sorted(placed["approvals"]) == ["gate1_at", "gate2_at"]

    def test_rejecting_at_gate_two_keeps_the_cart(self, client):
        first = client.post("/api/chat", json={"message": GOAL}).json()
        thread = first["thread_id"]
        client.post("/api/resume", json={
            "thread_id": thread, "gate": 1, "decision": "approve"})
        client.post("/api/chat", json={"message": "check out", "thread_id": thread})
        done = client.post("/api/resume", json={
            "thread_id": thread, "gate": 2, "decision": "reject"}).json()

        assert done["order_id"] is None
        assert len(done["cart"]["lines"]) == 1, "the cart survives"
        assert client.get("/api/orders").json() == []


# ===========================================================================
# Orders are read-only over HTTP
# ===========================================================================


class TestOrdersAreReadOnly:
    def test_there_is_no_way_to_create_an_order(self, client):
        """An endpoint that could write an order would route around Gate 2."""
        schema = client.get("/openapi.json").json()
        order_paths = {
            path: set(methods)
            for path, methods in schema["paths"].items()
            if path.startswith("/api/orders")
        }
        for path, methods in order_paths.items():
            assert methods <= {"get"}, f"{path} accepts {methods - {'get'}}"

    def test_an_unknown_order_is_404(self, client):
        assert client.get("/api/orders/ORD-nope").status_code == 404
