"""Orchestration: load history -> run agent -> persist run/trace/approvals/messages. Routers stay thin."""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from fastapi import HTTPException
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from ..config import Settings
from ..core.agent import AgentResult, Decision, RunState, RunStatus, SupportAgent
from ..core.ports import Retriever
from ..core.tools import ToolContext
from ..db.models import AgentRun, Approval, Conversation, Message, TraceStep, User, utcnow
from ..db.repos import SqlOrderRepo
from .schemas import ChatResponse

AWAITING_MESSAGE = (
    "I've sent your request to a member of our team for review. "
    "You'll see an update in this conversation as soon as it's been looked at."
)
HISTORY_LIMIT = 20


class ChatService:
    def __init__(self, session: AsyncSession, agent: SupportAgent, retriever: Retriever, settings: Settings):
        self.s, self.agent, self.retriever, self.settings = session, agent, retriever, settings

    def _ctx(self, user_id: int, run_id: str) -> ToolContext:
        return ToolContext(user_id=user_id, orders=SqlOrderRepo(self.s), retriever=self.retriever, run_id=run_id)

    # ------------------------------------------------------------------ chat

    async def chat(self, user: User, message: str, conversation_id: str | None) -> ChatResponse:
        await self._enforce_daily_budget(user.id)
        conv = await self._get_or_create_conversation(user, conversation_id)
        history = await self._history(conv.id)

        self.s.add(Message(conversation_id=conv.id, role="user", content=message))
        run = AgentRun(id=uuid4().hex, user_id=user.id, conversation_id=conv.id, status="running",
                       model=self.agent.llm.model)
        self.s.add(run)
        await self.s.flush()

        t0 = time.perf_counter()
        result = await self.agent.run(self._ctx(user.id, run.id), history, message)
        approval_ids = await self._persist(run, result, (time.perf_counter() - t0) * 1000)
        await self.s.commit()
        return self._response(conv.id, run.id, result, approval_ids)

    # ------------------------------------------------------------------ approvals

    async def decide(self, approval_id: int, admin: User, approve: bool, note: str | None) -> dict:
        res = await self.s.execute(
            update(Approval)
            .where(Approval.id == approval_id, Approval.status == "pending")
            .values(status="approved" if approve else "rejected", decided_by=admin.email,
                    decided_at=utcnow(), note=note)
        )
        if res.rowcount != 1:  # atomic compare-and-set: a second click / second admin loses cleanly
            raise HTTPException(409, "Approval not found or already decided")
        await self.s.flush()

        appr = (await self.s.execute(select(Approval).where(Approval.id == approval_id)
                                     .execution_options(populate_existing=True))).scalar_one()
        still_pending = (await self.s.execute(
            select(func.count()).select_from(Approval).where(Approval.run_id == appr.run_id, Approval.status == "pending")
        )).scalar_one()
        if still_pending:
            await self.s.commit()
            return {"approval_id": approval_id, "run_status": "awaiting_approval", "remaining": still_pending}

        # Claim the run so two admins finishing simultaneously can't resume it twice.
        claim = await self.s.execute(
            update(AgentRun).where(AgentRun.id == appr.run_id, AgentRun.status == "awaiting_approval")
            .values(status="resuming")
        )
        if claim.rowcount != 1:
            await self.s.commit()
            return {"approval_id": approval_id, "run_status": "already_resumed"}

        run = (await self.s.execute(select(AgentRun).where(AgentRun.id == appr.run_id)
                                    .execution_options(populate_existing=True))).scalar_one()
        state = RunState.from_dict(run.state or {})
        pending_ids = {p.tool_use_id for p in state.pending}
        rows = (await self.s.execute(select(Approval).where(Approval.run_id == run.id))).scalars().all()
        decisions = {r.tool_use_id: Decision(r.status == "approved", r.decided_by or "unknown", r.note)
                     for r in rows if r.tool_use_id in pending_ids}

        t0 = time.perf_counter()
        result = await self.agent.resume(self._ctx(run.user_id, run.id), state, decisions)
        await self._persist(run, result, (time.perf_counter() - t0) * 1000)
        await self.s.commit()
        return {"approval_id": approval_id, "run_status": run.status,
                "reply": result.reply.model_dump() if result.reply else None}

    # ------------------------------------------------------------------ helpers

    async def _persist(self, run: AgentRun, result: AgentResult, elapsed_ms: float) -> list[int]:
        run.status = result.status.value
        run.error = result.error
        run.input_tokens += result.usage.input_tokens
        run.output_tokens += result.usage.output_tokens
        run.cost_usd += result.cost_usd
        run.latency_ms += elapsed_ms

        start = (await self.s.execute(
            select(func.count()).select_from(TraceStep).where(TraceStep.run_id == run.id)
        )).scalar_one()
        for i, st in enumerate(result.trace):
            self.s.add(TraceStep(run_id=run.id, idx=start + i, kind=st.kind, name=st.name[:64], ok=st.ok,
                                 latency_ms=st.latency_ms, input_tokens=st.input_tokens,
                                 output_tokens=st.output_tokens, cost_usd=st.cost_usd, detail=st.detail))

        approvals: list[Approval] = []
        if result.status is RunStatus.AWAITING_APPROVAL:
            run.state = result.state.to_dict()
            for p in result.pending:
                a = Approval(run_id=run.id, tool_use_id=p.tool_use_id, tool_name=p.name, args=p.args)
                approvals.append(a)
                self.s.add(a)
            self.s.add(Message(conversation_id=run.conversation_id, role="assistant", content=AWAITING_MESSAGE))
        else:
            run.state = None
            run.reply = result.reply.model_dump(mode="json")
            self.s.add(Message(conversation_id=run.conversation_id, role="assistant", content=result.reply.message))
        await self.s.flush()
        return [a.id for a in approvals]

    def _response(self, conv_id: str, run_id: str, result: AgentResult, approval_ids: list[int]) -> ChatResponse:
        text = AWAITING_MESSAGE if result.status is RunStatus.AWAITING_APPROVAL else result.reply.message
        return ChatResponse(conversation_id=conv_id, run_id=run_id, status=result.status.value,
                            reply=result.reply, pending_approval_ids=approval_ids, message=text)

    async def _get_or_create_conversation(self, user: User, conversation_id: str | None) -> Conversation:
        if conversation_id:
            conv = await self.s.get(Conversation, conversation_id)
            if conv is None or conv.user_id != user.id:  # same 404 either way: no existence oracle
                raise HTTPException(404, "Conversation not found")
            return conv
        conv = Conversation(id=uuid4().hex, user_id=user.id)
        self.s.add(conv)
        await self.s.flush()
        return conv

    async def _history(self, conversation_id: str) -> list[dict]:
        rows = (await self.s.execute(
            select(Message).where(Message.conversation_id == conversation_id)
            .order_by(Message.id.desc()).limit(HISTORY_LIMIT)
        )).scalars().all()
        return [{"role": m.role, "content": m.content} for m in reversed(rows)]

    async def _enforce_daily_budget(self, user_id: int) -> None:
        start = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        spent = (await self.s.execute(
            select(func.coalesce(func.sum(AgentRun.cost_usd), 0.0))
            .where(AgentRun.user_id == user_id, AgentRun.created_at >= start)
        )).scalar_one()
        if spent >= self.settings.daily_user_budget_usd:
            raise HTTPException(429, "Daily usage limit reached. Please try again tomorrow.",
                                headers={"Retry-After": str(int((start + timedelta(days=1) - datetime.now(timezone.utc)).total_seconds()))})
