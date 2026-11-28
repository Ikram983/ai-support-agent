"""App factory. `create_app(settings, llm=..., embedder=...)` lets tests inject a scripted LLM and SQLite."""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from .api.routes import router
from .config import Settings
from .core.agent import SupportAgent
from .core.llm import LLM
from .core.llm_factory import make_llm
from .core.ratelimit import SlidingWindowLimiter
from .core.tools import build_registry
from .db.repos import chunk_count, ingest_chunks
from .db.session import init_db, make_engine, make_sessionmaker
from .logging_setup import request_id_var, setup_logging
from .rag.chunking import load_chunks
from .rag.embeddings import Embedder, HashEmbedder, VoyageEmbedder

log = logging.getLogger("app")
STATIC = Path(__file__).parent / "static"


def build_embedder(s: Settings) -> Embedder:
    if s.embed_provider == "voyage":
        if not s.voyage_api_key:
            raise RuntimeError("EMBED_PROVIDER=voyage requires VOYAGE_API_KEY")
        return VoyageEmbedder(s.voyage_api_key, dim=s.embed_dim)
    return HashEmbedder(s.embed_dim)


def create_app(settings: Settings | None = None, *, llm: LLM | None = None, embedder: Embedder | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    setup_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine = make_engine(settings.database_url)
        sessionmaker = make_sessionmaker(engine)
        emb = embedder or build_embedder(settings)
        the_llm = llm or make_llm(settings.llm_provider, settings.llm_api_key, settings.llm_model,
                                  settings.deepseek_base_url)

        app.state.settings, app.state.engine, app.state.sessionmaker, app.state.embedder = settings, engine, sessionmaker, emb
        app.state.agent = SupportAgent(
            the_llm, build_registry(settings.auto_refund_limit_cents),
            prices=settings.prices, max_cost_usd=settings.run_budget_usd,
        )
        app.state.limiters = {
            "chat": SlidingWindowLimiter(settings.rate_limit_chat_per_min, 60),
            "auth": SlidingWindowLimiter(settings.rate_limit_auth_per_min, 60),
        }
        if settings.auto_create_tables:
            await init_db(engine)
        if settings.auto_ingest_kb:
            async with sessionmaker() as s:
                if await chunk_count(s) == 0:
                    n = await ingest_chunks(s, emb, load_chunks(settings.kb_dir))
                    await s.commit()
                    log.info("knowledge base ingested", extra={"chunks": n})
        log.info("startup complete", extra={"env": settings.env, "model": the_llm.model})
        yield
        await engine.dispose()

    app = FastAPI(title="AI Support Agent", version="0.1.0", lifespan=lifespan)
    if settings.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins),
                           allow_methods=["GET", "POST"], allow_headers=["Authorization", "Content-Type"])

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        token = request_id_var.set(rid)
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            log.exception("unhandled_error", extra={"path": request.url.path})
            response = JSONResponse({"detail": "Internal server error", "request_id": rid}, status_code=500)
        response.headers["x-request-id"] = rid
        response.headers["x-content-type-options"] = "nosniff"
        log.info("request", extra={"method": request.method, "path": request.url.path,
                                   "status": response.status_code,
                                   "duration_ms": round((time.perf_counter() - t0) * 1000, 1)})
        request_id_var.reset(token)
        return response

    app.include_router(router)

    @app.get("/", include_in_schema=False)
    async def index():
        return FileResponse(STATIC / "index.html")

    return app


def app_factory() -> FastAPI:  # for `uvicorn app.main:app_factory --factory`
    return create_app()
