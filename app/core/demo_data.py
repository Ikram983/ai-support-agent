"""Deterministic demo orders shared by the SQL seed script, unit tests and the eval harness."""

from __future__ import annotations

from datetime import datetime, timedelta

from .schemas import OrderDTO, OrderItem, ShipmentDTO, ShipmentEvent


def build_demo_data(user_ids: dict[str, int], now: datetime) -> tuple[list[OrderDTO], list[ShipmentDTO]]:
    a, b = user_ids["alice"], user_ids["bob"]
    d = timedelta
    orders = [
        OrderDTO(order_id="ORD-1001", user_id=a, status="delivered", total_cents=12900,
                 items=[OrderItem(name="Wireless Headphones", qty=1, unit_price_cents=12900)],
                 created_at=now - d(days=9), delivered_at=now - d(days=5)),
        OrderDTO(order_id="ORD-1002", user_id=a, status="shipped", total_cents=7300,
                 items=[OrderItem(name="USB-C Hub", qty=1, unit_price_cents=4900),
                        OrderItem(name="USB-C Cable", qty=2, unit_price_cents=1200)],
                 created_at=now - d(days=3)),
        OrderDTO(order_id="ORD-1003", user_id=a, status="delivered", total_cents=7900,
                 items=[OrderItem(name="Desk Lamp", qty=1, unit_price_cents=7900)],
                 created_at=now - d(days=50), delivered_at=now - d(days=45)),
        OrderDTO(order_id="ORD-2001", user_id=b, status="delivered", total_cents=15900,
                 items=[OrderItem(name="Mechanical Keyboard", qty=1, unit_price_cents=15900)],
                 created_at=now - d(days=6), delivered_at=now - d(days=3)),
    ]
    shipments = [
        ShipmentDTO(order_id="ORD-1001", carrier="DemoExpress", tracking_number="DX100100100", status="delivered",
                    events=[ShipmentEvent(at=now - d(days=8), description="Picked up", location="Portland, OR"),
                            ShipmentEvent(at=now - d(days=5), description="Delivered", location="Phoenix, AZ")]),
        ShipmentDTO(order_id="ORD-1002", carrier="DemoExpress", tracking_number="DX100200200", status="in_transit",
                    eta=now + d(days=2),
                    events=[ShipmentEvent(at=now - d(days=2), description="Picked up", location="Portland, OR"),
                            ShipmentEvent(at=now - d(hours=10), description="Arrived at sorting facility", location="Las Vegas, NV")]),
        ShipmentDTO(order_id="ORD-1003", carrier="DemoExpress", tracking_number="DX100300300", status="delivered",
                    events=[ShipmentEvent(at=now - d(days=45), description="Delivered", location="Phoenix, AZ")]),
        ShipmentDTO(order_id="ORD-2001", carrier="DemoExpress", tracking_number="DX200100100", status="delivered",
                    events=[ShipmentEvent(at=now - d(days=3), description="Delivered", location="Austin, TX")]),
    ]
    return orders, shipments
