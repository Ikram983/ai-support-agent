"""Ports (interfaces) the agent depends on. SQL and in-memory adapters both implement these."""

from __future__ import annotations

from typing import Protocol

from .schemas import OrderDTO, Passage, RefundResult, ShipmentDTO


class OrderRepo(Protocol):
    async def get_order(self, user_id: int, order_id: str) -> OrderDTO | None: ...

    async def list_orders(self, user_id: int, limit: int = 5) -> list[OrderDTO]: ...

    async def get_shipment(self, user_id: int, order_id: str) -> ShipmentDTO | None: ...

    async def apply_refund(
        self, user_id: int, order_id: str, amount_cents: int, reason: str, approved_by: str
    ) -> RefundResult: ...


class Retriever(Protocol):
    async def search(self, query: str, k: int = 4) -> list[Passage]: ...
