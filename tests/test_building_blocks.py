"""Unit tests for retry, rate limiting, auth primitives, cost, business rules and RAG."""

import jwt
import pytest

from app.core.cost import estimate_cost
from app.core.ratelimit import SlidingWindowLimiter
from app.core.retry import is_retryable, retry_async
from app.core.rules import check_refund
from app.core.security import create_access_token, decode_access_token, hash_password, verify_password
from app.core.types import Usage
from app.rag.chunking import chunk_markdown, load_chunks
from tests.conftest import ALICE, NOW

# ------------------------------------------------------------------ retry


class Http(Exception):
    def __init__(self, status):
        self.status_code = status


def test_retry_recovers_from_transient_errors(run):
    calls, sleeps = [], []

    async def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise Http(429)
        return "ok"

    async def fake_sleep(s):
        sleeps.append(s)

    assert run(retry_async(flaky, attempts=3, sleep=fake_sleep, rng=lambda: 0.0)) == "ok"
    assert len(calls) == 3 and sleeps == [0.25, 0.5]  # exponential backoff, jitter floor


def test_retry_gives_up_and_skips_non_retryable(run):
    async def sleep(_):
        pass

    n = []

    async def always_500():
        n.append(1)
        raise Http(500)

    with pytest.raises(Http):
        run(retry_async(always_500, attempts=3, sleep=sleep))
    assert len(n) == 3

    m = []

    async def bad_request():
        m.append(1)
        raise Http(400)

    with pytest.raises(Http):
        run(retry_async(bad_request, attempts=3, sleep=sleep))
    assert len(m) == 1
    assert is_retryable(Http(529)) and not is_retryable(Http(401)) and is_retryable(TimeoutError())


# ------------------------------------------------------------------ rate limit


def test_sliding_window_limiter():
    t = [0.0]
    rl = SlidingWindowLimiter(limit=2, window_s=10, clock=lambda: t[0])
    assert rl.check("u")[0] and rl.check("u")[0]
    allowed, retry_after = rl.check("u")
    assert not allowed and retry_after == 10
    assert rl.check("other")[0]  # keys are independent
    t[0] = 10.1
    assert rl.check("u")[0]  # window slid


# ------------------------------------------------------------------ security


def test_password_hashing():
    h = hash_password("correct horse battery")
    assert verify_password("correct horse battery", h)
    assert not verify_password("wrong", h)
    assert not verify_password("x", "garbage")
    assert hash_password("a") != hash_password("a")  # salted


def test_jwt_roundtrip_expiry_and_tamper():
    secret = "s" * 40
    tok = create_access_token(42, secret, 60, now=1_000_000_000)  # issued in 2001, long expired
    fresh = create_access_token(42, secret, 60)
    assert decode_access_token(fresh, secret) == 42
    with pytest.raises(jwt.PyJWTError):
        decode_access_token(tok, secret)  # expired long ago
    with pytest.raises(jwt.PyJWTError):
        decode_access_token(fresh, "x" * 40)  # wrong key
    with pytest.raises(jwt.PyJWTError):
        decode_access_token(fresh[:-3] + "abc", secret)  # tampered


# ------------------------------------------------------------------ cost / rules


def test_cost_estimation_and_unknown_model():
    assert estimate_cost("claude-sonnet-5-5", Usage(1_000_000, 1_000_000)) == 18.0
    assert estimate_cost("mystery-model", Usage(10, 10)) == 0.0


def test_refund_rules(run, repo):
    o = lambda oid: run(repo.get_order(ALICE, oid))  # noqa: E731
    assert check_refund(o("ORD-1001"), 12900, now=NOW) is None
    assert "exceeds" in check_refund(o("ORD-1001"), 13000, now=NOW)
    assert "Only delivered" in check_refund(o("ORD-1002"), 100, now=NOW)
    assert "return window" in check_refund(o("ORD-1003"), 100, now=NOW)


def test_full_refund_blocks_second_refund(run, repo):
    assert run(repo.apply_refund(ALICE, "ORD-1001", 12900, "x", "admin")).ok
    second = run(repo.apply_refund(ALICE, "ORD-1001", 100, "x", "admin"))
    assert not second.ok and "already been fully refunded" in second.detail


def test_refund_on_someone_elses_order_fails(run, repo):
    assert not run(repo.apply_refund(ALICE, "ORD-2001", 100, "x", "admin")).ok


# ------------------------------------------------------------------ RAG


def test_chunking_keeps_heading_context_and_size():
    md = "# Doc\n\n## Alpha\n\n" + ("word " * 400) + "\n\n## Beta\n\nshort"
    chunks = chunk_markdown(md, source="d.md", max_chars=500, overlap=50)
    assert all(len(c.text) <= 500 + 60 for c in chunks)
    assert any(c.text.startswith("Doc > Beta") for c in chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))


@pytest.mark.parametrize("query,expected_source", [
    ("how many days do I have to return an item", "returns_and_refunds.md"),
    ("my package has no tracking updates", "shipping.md"),
    ("is battery covered under warranty", "warranty.md"),
    ("I forgot my password", "account_help.md"),
])
def test_retrieval_finds_the_right_document(run, retriever, query, expected_source):
    top = run(retriever.search(query, 2))
    assert expected_source in [p.source for p in top], [p.source for p in top]


def test_all_company_docs_chunk():
    assert len(load_chunks("docs/company")) >= 8
