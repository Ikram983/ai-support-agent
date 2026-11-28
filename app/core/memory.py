"""In-memory adapters: used by unit tests and the eval harness (no database needed)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone

from .rules import check_refund
from .schemas import OrderDTO, RefundResult, ShipmentDTO


class InMemoryOrderRepo:
    def __init__(
        self,
        orders: list[OrderDTO],
        shipments: list[ShipmentDTO],
        now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ):
        self._orders = {(o.user_id, o.order_id): o for o in orders}
        self._shipments = {s.order_id: s for s in shipments}
        self._now = now
        self.refunds: list[dict] = []

    async def get_order(self, user_id: int, order_id: str) -> OrderDTO | None:
        return self._orders.get((user_id, order_id))

    async def list_orders(self, user_id: int, limit: int = 5) -> list[OrderDTO]:
        mine = [o for (uid, _), o in self._orders.items() if uid == user_id]
        return sorted(mine, key=lambda o: o.created_at, reverse=True)[:limit]

    async def get_shipment(self, user_id: int, order_id: str) -> ShipmentDTO | None:
        return self._shipments.get(order_id) if (user_id, order_id) in self._orders else None

    async def apply_refund(self, user_id, order_id, amount_cents, reason, approved_by) -> RefundResult:
        order = self._orders.get((user_id, order_id))
        if order is None:
            return RefundResult(ok=False, order_id=order_id, amount_cents=amount_cents,
                                detail="Order not found on this account.")
        err = check_refund(order, amount_cents, now=self._now())
        if err:
            return RefundResult(ok=False, order_id=order_id, amount_cents=amount_cents, detail=err)
        order.refunded_cents += amount_cents
        if order.refunded_cents >= order.total_cents:
            order.status = "refunded"
        self.refunds.append({"order_id": order_id, "amount_cents": amount_cents, "reason": reason,
                             "approved_by": approved_by})
        return RefundResult(ok=True, order_id=order_id, amount_cents=amount_cents,
                            detail="Refund applied. Funds arrive in 5-7 business days.")
