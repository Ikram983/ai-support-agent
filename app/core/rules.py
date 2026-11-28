"""Business rules enforced in CODE, not in the prompt. The model can ask; these decide."""

from __future__ import annotations

from datetime import datetime, timezone

from .schemas import OrderDTO


def ensure_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def check_refund(order: OrderDTO, amount_cents: int, *, now: datetime, window_days: int = 30) -> str | None:
    """Return a human-readable reason the refund is NOT allowed, or None if it is."""
    remaining = order.total_cents - order.refunded_cents
    if order.status == "refunded" or remaining <= 0:
        return "This order has already been fully refunded."
    if order.status != "delivered" or order.delivered_at is None:
        return "Only delivered orders can be refunded. Undelivered orders must be cancelled or wait for delivery."
    if (ensure_utc(now) - ensure_utc(order.delivered_at)).days > window_days:
        return f"The order was delivered more than {window_days} days ago, outside the return window."
    if amount_cents > remaining:
        return f"Requested amount exceeds the refundable balance of {remaining} cents."
    return None
