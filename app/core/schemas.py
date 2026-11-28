"""Pydantic models: the structured reply contract, domain DTOs, and tool argument schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

Intent = Literal[
    "order_status", "shipping", "refund", "product_info", "policy", "account", "other"
]


class AgentReply(BaseModel):
    """The ONLY way the agent talks to the customer. Predictable fields -> predictable UI/analytics."""

    message: str = Field(min_length=1, max_length=2000, description="Customer-facing answer.")
    intent: Intent = Field(description="What the customer was mainly asking about.")
    confidence: float = Field(ge=0, le=1, description="Honest self-assessed confidence, 0 to 1.")
    needs_human: bool = Field(
        default=False, description="True if a human teammate should take over this conversation."
    )
    order_id: str | None = Field(default=None, description="Order the answer is about, if any.")
    sources: list[str] = Field(
        default_factory=list, max_length=5, description="Knowledge-base document titles used."
    )


class OrderItem(BaseModel):
    name: str
    qty: int
    unit_price_cents: int


class OrderDTO(BaseModel):
    order_id: str
    user_id: int
    status: str
    total_cents: int
    currency: str = "USD"
    refunded_cents: int = 0
    items: list[OrderItem]
    created_at: datetime
    delivered_at: datetime | None = None


class ShipmentEvent(BaseModel):
    at: datetime
    description: str
    location: str | None = None


class ShipmentDTO(BaseModel):
    order_id: str
    carrier: str
    tracking_number: str
    status: str
    eta: datetime | None = None
    events: list[ShipmentEvent] = Field(default_factory=list)


class RefundResult(BaseModel):
    ok: bool
    order_id: str
    amount_cents: int
    detail: str


class Passage(BaseModel):
    title: str
    source: str
    text: str
    score: float


# ---- tool argument models (their JSON schema is what the LLM sees) ----


class LookupOrderArgs(BaseModel):
    order_id: str = Field(description="Order number, e.g. ORD-1001")


class ListOrdersArgs(BaseModel):
    limit: int = Field(default=5, ge=1, le=10, description="How many recent orders to return.")


class ShipmentArgs(BaseModel):
    order_id: str = Field(description="Order number, e.g. ORD-1001")


class SearchKBArgs(BaseModel):
    query: str = Field(min_length=3, max_length=300, description="What to look up in company docs.")
    top_k: int = Field(default=4, ge=1, le=6)


class RefundArgs(BaseModel):
    order_id: str = Field(description="Order number, e.g. ORD-1001")
    amount_cents: int = Field(gt=0, description="Refund amount in cents (e.g. 1299 = $12.99).")
    reason: str = Field(min_length=3, max_length=300, description="Short reason for the refund.")
