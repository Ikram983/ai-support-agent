from __future__ import annotations

from collections.abc import AsyncIterator

import jwt
from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from ..core.security import decode_access_token
from ..db.models import User
from .service import ChatService

bearer = HTTPBearer(auto_error=False)


async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
    async with request.app.state.sessionmaker() as session:
        yield session


async def current_user(
    request: Request,
    creds: HTTPAuthorizationCredentials | None = Depends(bearer),
    session: AsyncSession = Depends(get_session),
) -> User:
    unauthorized = HTTPException(401, "Invalid or missing credentials", headers={"WWW-Authenticate": "Bearer"})
    if creds is None:
        raise unauthorized
    try:
        user_id = decode_access_token(creds.credentials, request.app.state.settings.jwt_secret)
    except (jwt.PyJWTError, ValueError):
        raise unauthorized from None
    user = await session.get(User, user_id)  # re-read each request: role changes/deletions take effect at once
    if user is None:
        raise unauthorized
    return user


async def require_admin(user: User = Depends(current_user)) -> User:
    if not user.is_admin:
        raise HTTPException(403, "Admin access required")
    return user


def enforce_rate_limit(request: Request, limiter_name: str, key: str) -> None:
    allowed, retry_after = request.app.state.limiters[limiter_name].check(key)
    if not allowed:
        raise HTTPException(429, "Too many requests", headers={"Retry-After": str(int(retry_after) + 1)})


def get_service(request: Request, session: AsyncSession = Depends(get_session)) -> ChatService:
    st = request.app.state
    from ..db.repos import SqlRetriever

    retriever = SqlRetriever(session, st.embedder, st.engine.dialect.name)
    return ChatService(session, st.agent, retriever, st.settings)
