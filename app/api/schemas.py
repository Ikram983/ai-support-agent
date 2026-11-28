from __future__ import annotations

from pydantic import BaseModel, Field

from ..core.schemas import AgentReply

EMAIL_PATTERN = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"


class Credentials(BaseModel):
    email: str = Field(pattern=EMAIL_PATTERN, max_length=255)
    password: str = Field(min_length=8, max_length=128)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    is_admin: bool


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    conversation_id: str | None = None


class ChatResponse(BaseModel):
    conversation_id: str
    run_id: str
    status: str  # completed | awaiting_approval | failed
    reply: AgentReply | None = None
    pending_approval_ids: list[int] = []
    message: str  # always-present text to show the customer


class DecisionRequest(BaseModel):
    approve: bool
    note: str | None = Field(default=None, max_length=300)
