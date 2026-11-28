"""SQL adapters for the core ports (orders/refunds, vector search) and knowledge-base ingestion."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..core.rules import check_refund, ensure_utc
from ..core.schemas import OrderDTO, OrderItem, Passage, RefundResult, ShipmentDTO
from ..rag.chunking import Chunk
from ..rag.embeddings import Embedder, cosine
from .models import DocumentChunk, Order, Refund, Shipment


def _order_dto(o: Order) -> OrderDTO:
    return OrderDTO(
        order_id=o.order_number, user_id=o.user_id, status=o.status, total_cents=o.total_cents,
        currency=o.currency, refunded_cents=o.refunded_cents, items=[OrderItem(**i) for i in o.items],
        created_at=ensure_utc(o.created_at), delivered_at=ensure_utc(o.delivered_at) if o.delivered_at else None,
    )


class SqlOrderRepo:
    def __init__(self, session: AsyncSession, refund_window_days: int = 30):
        self.s = session
        self.window = refund_window_days

    async def get_order(self, user_id: int, order_id: str) -> OrderDTO | None:
        row = (await self.s.execute(
            select(Order).where(Order.order_number == order_id, Order.user_id == user_id)
        )).scalar_one_or_none()
        return _order_dto(row) if row else None

    async def list_orders(self, user_id: int, limit: int = 5) -> list[OrderDTO]:
        rows = (await self.s.execute(
            select(Order).where(Order.user_id == user_id).order_by(Order.created_at.desc()).limit(limit)
        )).scalars()
        return [_order_dto(r) for r in rows]

    async def get_shipment(self, user_id: int, order_id: str) -> ShipmentDTO | None:
        row = (await self.s.execute(
            select(Shipment, Order.order_number).join(Order, Order.id == Shipment.order_id)
            .where(Order.order_number == order_id, Order.user_id == user_id)
        )).first()
        if row is None:
            return None
        sh, number = row
        return ShipmentDTO(order_id=number, carrier=sh.carrier, tracking_number=sh.tracking_number,
                           status=sh.status, eta=ensure_utc(sh.eta) if sh.eta else None, events=sh.events or [])

    async def apply_refund(self, user_id: int, order_id: str, amount_cents: int, reason: str,
                           approved_by: str) -> RefundResult:
        # FOR UPDATE serialises concurrent refunds on Postgres so the balance check can't be raced.
        row = (await self.s.execute(
            select(Order).where(Order.order_number == order_id, Order.user_id == user_id).with_for_update()
        )).scalar_one_or_none()
        if row is None:
            return RefundResult(ok=False, order_id=order_id, amount_cents=amount_cents,
                                detail="Order not found on this account.")
        err = check_refund(_order_dto(row), amount_cents, now=datetime.now(timezone.utc), window_days=self.window)
        if err:
            return RefundResult(ok=False, order_id=order_id, amount_cents=amount_cents, detail=err)
        row.refunded_cents += amount_cents
        if row.refunded_cents >= row.total_cents:
            row.status = "refunded"
        self.s.add(Refund(order_id=row.id, amount_cents=amount_cents, reason=reason[:300], approved_by=approved_by))
        await self.s.flush()
        return RefundResult(ok=True, order_id=order_id, amount_cents=amount_cents,
                            detail="Refund applied. Funds arrive in 5-7 business days.")


class SqlRetriever:
    """pgvector cosine search on Postgres; brute-force in Python on SQLite (tests)."""

    def __init__(self, session: AsyncSession, embedder: Embedder, dialect: str):
        self.s, self.embedder, self.dialect = session, embedder, dialect

    async def search(self, query: str, k: int = 4) -> list[Passage]:
        (qv,) = await self.embedder.embed([query], kind="query")
        if self.dialect == "postgresql":
            dist = DocumentChunk.embedding.cosine_distance(qv)
            rows = (await self.s.execute(
                select(DocumentChunk, dist.label("dist")).order_by(dist).limit(k)
            )).all()
            return [Passage(title=c.title, source=c.source, text=c.text, score=round(1 - d, 4)) for c, d in rows]
        chunks = (await self.s.execute(select(DocumentChunk))).scalars().all()
        scored = sorted(((cosine(qv, c.embedding), c) for c in chunks), key=lambda t: t[0], reverse=True)
        return [Passage(title=c.title, source=c.source, text=c.text, score=round(s, 4)) for s, c in scored[:k]]


async def ingest_chunks(session: AsyncSession, embedder: Embedder, chunks: list[Chunk], *, replace: bool = True) -> int:
    if replace:
        await session.execute(delete(DocumentChunk))
    vectors = await embedder.embed([c.text for c in chunks], kind="document")
    for c, v in zip(chunks, vectors, strict=True):
        session.add(DocumentChunk(source=c.source, title=c.title, chunk_index=c.index, text=c.text, embedding=v))
    await session.flush()
    return len(chunks)


async def chunk_count(session: AsyncSession) -> int:
    return (await session.execute(select(func.count()).select_from(DocumentChunk))).scalar_one()
