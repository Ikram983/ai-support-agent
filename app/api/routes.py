from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.exc import IntegrityError

from ..core.security import DUMMY_HASH, create_access_token, hash_password, verify_password
from ..db.models import AgentRun, Approval, Conversation, Message, TraceStep, User
from .deps import current_user, enforce_rate_limit, get_service, get_session, require_admin
from .schemas import ChatRequest, ChatResponse, Credentials, DecisionRequest, TokenResponse
from .service import ChatService

router = APIRouter()


def _client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


# ------------------------------------------------------------------ health


@router.get("/healthz", tags=["ops"])
async def healthz():
    return {"status": "ok"}  # liveness: process is up


@router.get("/readyz", tags=["ops"])
async def readyz(session: AsyncSession = Depends(get_session)):
    await session.execute(text("SELECT 1"))  # readiness: DB reachable
    return {"status": "ready"}


# ------------------------------------------------------------------ auth


@router.post("/v1/auth/register", response_model=TokenResponse, status_code=201, tags=["auth"])
async def register(body: Credentials, request: Request, session: AsyncSession = Depends(get_session)):
    enforce_rate_limit(request, "auth", _client_ip(request))
    email = body.email.lower()
    user = User(email=email, password_hash=hash_password(body.password),
                is_admin=email in request.app.state.settings.admin_emails)
    session.add(user)
    try:
        await session.commit()
    except IntegrityError:
        await session.rollback()
        raise HTTPException(409, "Email already registered") from None
    s = request.app.state.settings
    return TokenResponse(access_token=create_access_token(user.id, s.jwt_secret, s.jwt_ttl_minutes * 60),
                         is_admin=user.is_admin)


@router.post("/v1/auth/login", response_model=TokenResponse, tags=["auth"])
async def login(body: Credentials, request: Request, session: AsyncSession = Depends(get_session)):
    enforce_rate_limit(request, "auth", _client_ip(request))
    user = (await session.execute(select(User).where(User.email == body.email.lower()))).scalar_one_or_none()
    ok = verify_password(body.password, user.password_hash if user else DUMMY_HASH)  # equal work either way
    if not user or not ok:
        raise HTTPException(401, "Incorrect email or password")
    s = request.app.state.settings
    return TokenResponse(access_token=create_access_token(user.id, s.jwt_secret, s.jwt_ttl_minutes * 60),
                         is_admin=user.is_admin)


# ------------------------------------------------------------------ chat


@router.post("/v1/chat", response_model=ChatResponse, tags=["chat"])
async def chat(body: ChatRequest, request: Request, user: User = Depends(current_user),
               service: ChatService = Depends(get_service)):
    enforce_rate_limit(request, "chat", f"user:{user.id}")
    return await service.chat(user, body.message, body.conversation_id)


@router.get("/v1/conversations/{conversation_id}/messages", tags=["chat"])
async def messages(conversation_id: str, user: User = Depends(current_user),
                   session: AsyncSession = Depends(get_session)):
    conv = await session.get(Conversation, conversation_id)
    if conv is None or conv.user_id != user.id:
        raise HTTPException(404, "Conversation not found")
    rows = (await session.execute(select(Message).where(Message.conversation_id == conv.id)
                                  .order_by(Message.id))).scalars().all()
    return [{"role": m.role, "content": m.content, "at": m.created_at} for m in rows]


# ------------------------------------------------------------------ human approval (admin only)


@router.get("/v1/approvals", tags=["approvals"])
async def list_approvals(status: str = "pending", _: User = Depends(require_admin),
                         session: AsyncSession = Depends(get_session)):
    rows = (await session.execute(
        select(Approval, User.email).join(AgentRun, AgentRun.id == Approval.run_id)
        .join(User, User.id == AgentRun.user_id).where(Approval.status == status)
        .order_by(Approval.id.desc()).limit(100)
    )).all()
    return [{"id": a.id, "run_id": a.run_id, "tool": a.tool_name, "args": a.args, "status": a.status,
             "customer": email, "requested_at": a.requested_at, "decided_by": a.decided_by} for a, email in rows]


@router.post("/v1/approvals/{approval_id}/decision", tags=["approvals"])
async def decide(approval_id: int, body: DecisionRequest, admin: User = Depends(require_admin),
                 service: ChatService = Depends(get_service)):
    return await service.decide(approval_id, admin, body.approve, body.note)


# ------------------------------------------------------------------ observability (admin only)


@router.get("/v1/runs/{run_id}", tags=["observability"])
async def run_trace(run_id: str, _: User = Depends(require_admin), session: AsyncSession = Depends(get_session)):
    run = await session.get(AgentRun, run_id)
    if run is None:
        raise HTTPException(404, "Run not found")
    steps = (await session.execute(select(TraceStep).where(TraceStep.run_id == run_id)
                                   .order_by(TraceStep.idx))).scalars().all()
    return {
        "id": run.id, "status": run.status, "model": run.model, "error": run.error,
        "input_tokens": run.input_tokens, "output_tokens": run.output_tokens,
        "cost_usd": round(run.cost_usd, 6), "latency_ms": round(run.latency_ms, 1),
        "steps": [{"idx": s.idx, "kind": s.kind, "name": s.name, "ok": s.ok, "latency_ms": round(s.latency_ms, 1),
                   "input_tokens": s.input_tokens, "output_tokens": s.output_tokens,
                   "cost_usd": round(s.cost_usd, 6), "detail": s.detail} for s in steps],
    }


@router.get("/v1/admin/usage", tags=["observability"])
async def usage(_: User = Depends(require_admin), session: AsyncSession = Depends(get_session)):
    day = func.date(AgentRun.created_at)
    rows = (await session.execute(
        select(day, func.count(), func.sum(AgentRun.input_tokens), func.sum(AgentRun.output_tokens),
               func.sum(AgentRun.cost_usd), func.avg(AgentRun.latency_ms))
        .group_by(day).order_by(day.desc()).limit(14)
    )).all()
    return [{"day": str(d), "runs": n, "input_tokens": i or 0, "output_tokens": o or 0,
             "cost_usd": round(c or 0, 4), "avg_latency_ms": round(lat or 0, 1)} for d, n, i, o, c, lat in rows]
