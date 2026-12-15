"""The assistant endpoints.

    POST /api/chat     start or continue a conversation
    POST /api/resume   answer an approval gate
    GET  /api/threads/{id}   current state, for a page reload

----------------------------------------------------------------------------
A new message while a gate is open
----------------------------------------------------------------------------
The shopper is shown an approval card and types something else instead. The
graph is paused waiting for an answer that is never coming, and the new
message cannot start a run on a thread that is already mid-node.

So a message arriving against a paused thread **rejects the open gate
first**, then starts the new turn. Rejecting is the safe reading: ignoring
the card and asking for something else is not consent, and treating it as
approval would buy something on the strength of a changed subject.

----------------------------------------------------------------------------
Shapes
----------------------------------------------------------------------------
Responses are plain JSON rather than SSE. Decision C6 made streaming
optional, and the trace is returned whole in each response - enough for the
panel to render, without a second transport to get wrong. SSE can be layered
on later without changing these shapes.
"""

from __future__ import annotations

import uuid
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Response
from langgraph.types import Command
from pydantic import BaseModel, Field

from app.graph.build import get_graph, thread_config
from app.graph.state import initial_state
from app.schemas import Cart, Recommendation, Source, TraceEvent, format_pence

router = APIRouter(tags=["assistant"])

SESSION_COOKIE = "session_id"


# ===========================================================================
# Wire shapes
# ===========================================================================


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    thread_id: str | None = Field(
        None, description="Omit to start a new conversation."
    )


class ResumeRequest(BaseModel):
    thread_id: str
    gate: Literal[1, 2]
    decision: Literal["approve", "reject", "edit"]
    #: For an edit at Gate 1: the changed lines. Only size, colour and
    #: quantity are read from these; product and price come from the
    #: catalogue.
    lines: list[dict[str, Any]] | None = None


class CartLineOut(BaseModel):
    line_id: str
    product_id: str
    name: str
    size: str
    colour: str
    qty: int
    unit_price: str
    line_total: str
    source: str


class CartOut(BaseModel):
    lines: list[CartLineOut] = Field(default_factory=list)
    subtotal: str = "£0.00"
    delivery_option: str = "standard"
    delivery_fee: str = "£0.00"
    total: str = "£0.00"
    is_empty: bool = True


class TraceOut(BaseModel):
    agent: str
    step: str
    status: str
    detail: str | None = None
    tool: str | None = None
    duration_ms: int | None = None


class ChatResponse(BaseModel):
    """Everything the panel needs to render one turn."""

    thread_id: str
    route: str | None = None
    answer: str | None = None
    sources: list[Source] = Field(default_factory=list)
    products: list[str] = Field(default_factory=list)
    cart: CartOut = Field(default_factory=CartOut)
    trace: list[TraceOut] = Field(default_factory=list)
    #: Present when the graph is paused. The UI renders an approval card and
    #: disables the message box until it is answered.
    pending_gate: dict[str, Any] | None = None
    order_id: str | None = None
    error: str | None = None
    fallback_used: bool = False


# ===========================================================================
# Conversion
# ===========================================================================


def _cart_out(cart: Cart | None) -> CartOut:
    if cart is None or cart.is_empty:
        return CartOut()

    from app.services import catalog

    return CartOut(
        lines=[
            CartLineOut(
                line_id=line.line_id,
                product_id=line.product_id,
                name=catalog.get_product(line.product_id).name
                if catalog.product_exists(line.product_id)
                else line.product_id,
                size=line.size,
                colour=line.colour,
                qty=line.qty,
                unit_price=format_pence(line.unit_price_pence),
                line_total=format_pence(line.line_total_pence),
                source=line.source,
            )
            for line in cart.lines
        ],
        subtotal=format_pence(cart.subtotal_pence),
        delivery_option=cart.delivery.option,
        delivery_fee=format_pence(cart.delivery.fee_pence),
        total=format_pence(cart.total_pence),
        is_empty=False,
    )


def _trace_out(events: list[TraceEvent] | None, since: int = 0) -> list[TraceOut]:
    return [
        TraceOut(
            agent=event.agent,
            step=event.step,
            status=event.status,
            detail=event.detail,
            tool=event.tool,
            duration_ms=event.duration_ms,
        )
        for event in (events or [])[since:]
    ]


def _respond(thread_id: str, values: dict, trace_since: int = 0) -> ChatResponse:
    graph = get_graph()
    snapshot = graph.get_state(thread_config(thread_id))
    pending = snapshot.interrupts[0].value if snapshot.interrupts else None

    recommendation: Recommendation | None = values.get("recommendation")
    route = values.get("route")
    order = values.get("order")

    return ChatResponse(
        thread_id=thread_id,
        route=route.value if route is not None else None,
        answer=recommendation.text if recommendation else None,
        sources=recommendation.sources if recommendation else [],
        products=[c.product_id for c in (values.get("candidates") or [])],
        cart=_cart_out(values.get("cart")),
        trace=_trace_out(values.get("trace"), since=trace_since),
        pending_gate=pending,
        order_id=order.order_id if order is not None else None,
        error=values.get("error"),
        fallback_used=bool(recommendation and recommendation.fallback_used),
    )


# ===========================================================================
# Endpoints
# ===========================================================================


def _ensure_session(response: Response, session_id: str | None) -> str:
    """One demo shopper, but the cookie still identifies the session.

    Set on the response so a fresh browser gets one without a separate call.
    """
    resolved = session_id or f"s_{uuid.uuid4().hex[:10]}"
    if session_id is None:
        response.set_cookie(
            SESSION_COOKIE, resolved, httponly=True, samesite="lax", max_age=86400
        )
    return resolved


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest, response: Response, session_id: str | None = None) -> ChatResponse:
    """Start or continue a conversation."""
    graph = get_graph()
    session = _ensure_session(response, session_id)
    thread_id = request.thread_id or f"t_{uuid.uuid4().hex[:10]}"
    config = thread_config(thread_id)

    snapshot = graph.get_state(config)
    known = bool(snapshot.values)
    trace_before = len(snapshot.values.get("trace") or []) if known else 0

    # The shopper ignored an approval card and typed something else. Answer
    # the open gate as a rejection before starting the new turn - a changed
    # subject is not consent.
    if snapshot.interrupts:
        graph.invoke(Command(resume={"decision": "reject"}), config)

    payload = (
        {"messages": [("human", request.message)]}
        if known
        else initial_state(session, request.message)
    )

    try:
        values = graph.invoke(payload, config)
    except Exception as exc:  # a crashed turn must not take the server down
        raise HTTPException(
            status_code=500, detail=f"The turn failed: {type(exc).__name__}"
        ) from exc

    return _respond(thread_id, values, trace_since=trace_before)


@router.post("/resume", response_model=ChatResponse)
def resume(request: ResumeRequest) -> ChatResponse:
    """Answer an approval gate."""
    graph = get_graph()
    config = thread_config(request.thread_id)
    snapshot = graph.get_state(config)

    if not snapshot.values:
        raise HTTPException(status_code=404, detail="No such conversation.")
    if not snapshot.interrupts:
        raise HTTPException(
            status_code=409,
            detail="There is nothing waiting for approval on this conversation.",
        )

    waiting_for = snapshot.interrupts[0].value.get("gate")
    if waiting_for != request.gate:
        # Answering gate 1 when gate 2 is open would apply the wrong decision
        # to the wrong question.
        raise HTTPException(
            status_code=409,
            detail=f"Gate {waiting_for} is open, not gate {request.gate}.",
        )

    trace_before = len(snapshot.values.get("trace") or [])
    command: dict[str, Any] = {"decision": request.decision}
    if request.lines is not None:
        command["lines"] = request.lines

    try:
        values = graph.invoke(Command(resume=command), config)
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Resuming failed: {type(exc).__name__}"
        ) from exc

    return _respond(request.thread_id, values, trace_since=trace_before)


@router.get("/threads/{thread_id}", response_model=ChatResponse)
def get_thread(thread_id: str) -> ChatResponse:
    """Current state, so a page reload does not lose the conversation."""
    snapshot = get_graph().get_state(thread_config(thread_id))
    if not snapshot.values:
        raise HTTPException(status_code=404, detail="No such conversation.")
    return _respond(thread_id, snapshot.values)
