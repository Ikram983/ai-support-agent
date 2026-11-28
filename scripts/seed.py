"""Seed demo users, orders and shipments.

    python -m scripts.seed                 # passwords from SEED_*_PASSWORD env vars, else random (printed once)

Never ship fixed demo passwords to a public deployment.
"""

from __future__ import annotations

import asyncio
import os
import secrets
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings
from app.core.demo_data import build_demo_data
from app.core.security import hash_password
from app.db.models import Order, Shipment, User
from app.db.session import init_db, make_engine, make_sessionmaker

DEMO_USERS = {"alice": "alice@example.com", "bob": "bob@example.com", "admin": "admin@example.com"}


async def seed(sessionmaker: async_sessionmaker[AsyncSession], passwords: dict[str, str]) -> dict[str, int]:
    async with sessionmaker() as s:
        ids: dict[str, int] = {}
        for key, email in DEMO_USERS.items():
            user = (await s.execute(select(User).where(User.email == email))).scalar_one_or_none()
            if user is None:
                user = User(email=email, password_hash=hash_password(passwords[key]), is_admin=(key == "admin"))
                s.add(user)
                await s.flush()
            ids[key] = user.id

        orders, shipments = build_demo_data(ids, datetime.now(timezone.utc))
        by_number: dict[str, Order] = {}
        for o in orders:
            existing = (await s.execute(select(Order).where(Order.order_number == o.order_id))).scalar_one_or_none()
            if existing:
                by_number[o.order_id] = existing
                continue
            row = Order(order_number=o.order_id, user_id=o.user_id, status=o.status, total_cents=o.total_cents,
                        items=[i.model_dump() for i in o.items], created_at=o.created_at, delivered_at=o.delivered_at)
            s.add(row)
            await s.flush()
            by_number[o.order_id] = row
            sh = next(x for x in shipments if x.order_id == o.order_id)
            s.add(Shipment(order_id=row.id, carrier=sh.carrier, tracking_number=sh.tracking_number,
                           status=sh.status, eta=sh.eta, events=[e.model_dump(mode="json") for e in sh.events]))
        await s.commit()
        return ids


async def _main() -> None:
    settings = Settings.from_env()
    engine = make_engine(settings.database_url)
    await init_db(engine)
    passwords = {k: os.getenv(f"SEED_{k.upper()}_PASSWORD") or secrets.token_urlsafe(12) for k in DEMO_USERS}
    await seed(make_sessionmaker(engine), passwords)
    print("Seeded demo data. Accounts (shown once; set SEED_<NAME>_PASSWORD to choose your own):")
    for key, email in DEMO_USERS.items():
        print(f"  {email:22} {passwords[key]}")
    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(_main())
