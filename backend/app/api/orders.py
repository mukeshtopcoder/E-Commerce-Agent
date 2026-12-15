"""Order history.

    GET /api/orders            every order, newest first
    GET /api/orders/{id}       one order

Read-only. Orders are written by the checkout node after Gate 2, never here -
an endpoint that could create an order would be a way around the gate.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.schemas import Order
from app.services import orders as order_service

router = APIRouter(tags=["orders"])


@router.get("/orders", response_model=list[Order])
def list_orders(session_id: str | None = None) -> list[Order]:
    found = (
        order_service.orders_for_session(session_id)
        if session_id
        else order_service.load_orders()
    )
    return list(reversed(found))


@router.get("/orders/{order_id}", response_model=Order)
def get_order(order_id: str) -> Order:
    try:
        return order_service.get_order(order_id)
    except order_service.OrderError:
        raise HTTPException(status_code=404, detail=f"No order {order_id}.") from None
