"""Settings from environment variables. A plain dataclass: no extra dependency, trivial to override in tests."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

from .core.cost import DEFAULT_PRICES, Price
from pathlib import Path


def _load_dotenv(path: str = ".env") -> None:
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            value = value.split(" #")[0].strip().strip('"').strip("'")
            os.environ.setdefault(key.strip(), value)
_DEFAULT_SECRET = "change-me-to-a-random-string-of-at-least-32-chars"


def _normalize_db_url(url: str) -> str:
    # Hosts like Render/Heroku hand out postgres:// or postgresql://; SQLAlchemy async needs the driver.
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+asyncpg://" + url[len(prefix):]
    return url


def _csv(name: str) -> tuple[str, ...]:
    return tuple(x.strip().lower() for x in os.getenv(name, "").split(",") if x.strip())


@dataclass(frozen=True)
class Settings:
    env: str = "development"
    log_level: str = "INFO"
    database_url: str = "sqlite+aiosqlite:///./dev.db"
    auto_create_tables: bool = True
    jwt_secret: str = _DEFAULT_SECRET
    jwt_ttl_minutes: int = 60
    admin_emails: tuple[str, ...] = ()
    llm_provider: str = "deepseek"  # deepseek | anthropic
    anthropic_api_key: str | None = None
    deepseek_api_key: str | None = None
    deepseek_base_url: str = "https://api.deepseek.com"
    llm_model: str = "deepseek-chat"
    prices: dict[str, Price] = None  # type: ignore[assignment]
    run_budget_usd: float = 0.25
    daily_user_budget_usd: float = 1.0
    embed_provider: str = "hash"
    embed_dim: int = 256
    voyage_api_key: str | None = None
    kb_dir: str = "docs/company"
    auto_ingest_kb: bool = True
    auto_refund_limit_cents: int = 0
    rate_limit_chat_per_min: int = 20
    rate_limit_auth_per_min: int = 10
    cors_origins: tuple[str, ...] = ()

    @classmethod
    def from_env(cls) -> Settings:
        provider = os.getenv("LLM_PROVIDER", "deepseek").lower()
        prices = dict(DEFAULT_PRICES)
        if raw := os.getenv("MODEL_PRICES_JSON"):
            prices = {m: Price(*v) for m, v in json.loads(raw).items()}
        s = cls(
            env=os.getenv("APP_ENV", "development"),
            log_level=os.getenv("LOG_LEVEL", "INFO"),
            database_url=_normalize_db_url(os.getenv("DATABASE_URL", cls.database_url)),
            auto_create_tables=os.getenv("AUTO_CREATE_TABLES", "true").lower() == "true",
            jwt_secret=os.getenv("JWT_SECRET", _DEFAULT_SECRET),
            jwt_ttl_minutes=int(os.getenv("JWT_TTL_MINUTES", "60")),
            admin_emails=_csv("ADMIN_EMAILS"),
            llm_provider=provider,
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY") or None,
            deepseek_api_key=os.getenv("DEEPSEEK_API_KEY") or None,
            deepseek_base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            llm_model=os.getenv("LLM_MODEL") or ("claude-sonnet-5-5" if provider == "anthropic" else "deepseek-chat"),
            prices=prices,
            run_budget_usd=float(os.getenv("RUN_BUDGET_USD", "0.25")),
            daily_user_budget_usd=float(os.getenv("DAILY_USER_BUDGET_USD", "1.0")),
            embed_provider=os.getenv("EMBED_PROVIDER", "hash"),
            embed_dim=int(os.getenv("EMBED_DIM", "256")),
            voyage_api_key=os.getenv("VOYAGE_API_KEY") or None,
            kb_dir=os.getenv("KB_DIR", "docs/company"),
            auto_ingest_kb=os.getenv("AUTO_INGEST_KB", "true").lower() == "true",
            auto_refund_limit_cents=int(os.getenv("AUTO_REFUND_LIMIT_CENTS", "0")),
            rate_limit_chat_per_min=int(os.getenv("RATE_LIMIT_CHAT_PER_MIN", "20")),
            rate_limit_auth_per_min=int(os.getenv("RATE_LIMIT_AUTH_PER_MIN", "10")),
            cors_origins=tuple(x.strip() for x in os.getenv("CORS_ORIGINS", "").split(",") if x.strip()),
        )
        s.validate()
        return s

    @property
    def llm_api_key(self) -> str | None:
        return self.deepseek_api_key if self.llm_provider == "deepseek" else self.anthropic_api_key

    def validate(self) -> None:
        if self.env == "production" and (self.jwt_secret == _DEFAULT_SECRET or len(self.jwt_secret) < 32):
            raise RuntimeError("JWT_SECRET must be a random string of >= 32 characters in production")
