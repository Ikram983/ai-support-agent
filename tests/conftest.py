import asyncio
from datetime import datetime, timezone

import pytest

from app.core.demo_data import build_demo_data
from app.core.memory import InMemoryOrderRepo
from app.core.tools import ToolContext
from app.rag.chunking import load_chunks
from app.rag.embeddings import HashEmbedder
from app.rag.retriever import InMemoryRetriever

ALICE, BOB = 1, 2
NOW = datetime(2026, 11, 19, 12, 0, tzinfo=timezone.utc)


@pytest.fixture
def run():
    """Run a coroutine to completion (keeps tests free of async plugins)."""
    return asyncio.run


@pytest.fixture
def repo():
    orders, shipments = build_demo_data({"alice": ALICE, "bob": BOB}, NOW)
    return InMemoryOrderRepo(orders, shipments, now=lambda: NOW)


@pytest.fixture
def retriever():
    r = InMemoryRetriever(HashEmbedder(256))
    asyncio.run(r.add_chunks(load_chunks("docs/company")))
    return r


@pytest.fixture
def ctx(repo, retriever):
    return ToolContext(user_id=ALICE, orders=repo, retriever=retriever, run_id="run-1")
