"""End-to-end API tests (FastAPI + SQLite + scripted LLM). Skipped automatically if deps aren't installed."""

import asyncio
import sqlite3

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sqlalchemy")
pytest.importorskip("aiosqlite")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from app.config import Settings  # noqa: E402
from app.core.llm import ScriptedLLM, llm_response, tool_use  # noqa: E402
from app.db.session import init_db, make_engine, make_sessionmaker  # noqa: E402
from app.main import create_app  # noqa: E402
from scripts.seed import seed  # noqa: E402

MODEL = "claude-sonnet-5-5"
PW = {"alice": "alice-password", "bob": "bob-password", "admin": "admin-password"}


def reply_call(msg, intent="refund"):
    return llm_response(tool_use("submit_reply", {"message": msg, "intent": intent, "confidence": 0.9}), model=MODEL)


@pytest.fixture
def make_client(tmp_path):
    db = tmp_path / "test.db"

    async def prepare():
        engine = make_engine(f"sqlite+aiosqlite:///{db}")
        await init_db(engine)
        await seed(make_sessionmaker(engine), PW)
        await engine.dispose()

    asyncio.run(prepare())

    def build(llm, **overrides):
        settings = Settings(env="test", database_url=f"sqlite+aiosqlite:///{db}", jwt_secret="t" * 40,
                            admin_emails=("admin@example.com",), kb_dir="docs/company", **overrides)
        return TestClient(create_app(settings, llm=llm)), db

    return build


def login(client, who):
    r = client.post("/v1/auth/login", json={"email": f"{who}@example.com", "password": PW[who]})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def test_auth_required_and_health(make_client):
    llm = ScriptedLLM([], model=MODEL)
    client, _ = make_client(llm)
    with client:
        assert client.get("/healthz").json() == {"status": "ok"}
        assert client.get("/readyz").status_code == 200
        assert client.post("/v1/chat", json={"message": "hi"}).status_code == 401
        assert client.post("/v1/auth/login", json={"email": "alice@example.com", "password": "wrong-password"}).status_code == 401


def test_refund_flow_with_human_approval(make_client):
    refund = tool_use("request_refund", {"order_id": "ORD-1001", "amount_cents": 12900, "reason": "defective"})
    llm = ScriptedLLM([
        llm_response(tool_use("lookup_order", {"order_id": "ORD-1001"}), model=MODEL),
        llm_response(refund, model=MODEL),
        reply_call("Your refund of $129.00 was approved."),
    ], model=MODEL)
    client, db = make_client(llm)
    with client:
        alice, admin = login(client, "alice"), login(client, "admin")

        r = client.post("/v1/chat", json={"message": "Refund ORD-1001, it's defective"}, headers=alice)
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "awaiting_approval" and len(body["pending_approval_ids"]) == 1
        conv_id, approval_id = body["conversation_id"], body["pending_approval_ids"][0]

        # nothing has moved yet
        assert sqlite3.connect(db).execute("select refunded_cents from orders where order_number='ORD-1001'").fetchone()[0] == 0

        # customers cannot approve their own refunds
        assert client.get("/v1/approvals", headers=alice).status_code == 403
        assert client.post(f"/v1/approvals/{approval_id}/decision", json={"approve": True}, headers=alice).status_code == 403

        pending = client.get("/v1/approvals", headers=admin).json()
        assert [p["id"] for p in pending] == [approval_id] and pending[0]["customer"] == "alice@example.com"

        done = client.post(f"/v1/approvals/{approval_id}/decision", json={"approve": True}, headers=admin)
        assert done.status_code == 200 and done.json()["run_status"] == "completed"
        # a second decision on the same approval is rejected (atomic compare-and-set)
        assert client.post(f"/v1/approvals/{approval_id}/decision", json={"approve": True}, headers=admin).status_code == 409

        assert sqlite3.connect(db).execute("select refunded_cents from orders where order_number='ORD-1001'").fetchone()[0] == 12900
        assert sqlite3.connect(db).execute("select approved_by from refunds").fetchone()[0] == "admin@example.com"

        msgs = client.get(f"/v1/conversations/{conv_id}/messages", headers=alice).json()
        assert msgs[-1]["role"] == "assistant" and "approved" in msgs[-1]["content"]
        # another customer can't read this conversation
        assert client.get(f"/v1/conversations/{conv_id}/messages", headers=login(client, "bob")).status_code == 404

        trace = client.get(f"/v1/runs/{body['run_id']}", headers=admin).json()
        assert trace["status"] == "completed" and trace["cost_usd"] > 0
        kinds = [s["kind"] for s in trace["steps"]]
        assert kinds.count("llm") == 3 and "approval" in kinds and "tool" in kinds


def test_rejected_refund_moves_no_money(make_client):
    refund = tool_use("request_refund", {"order_id": "ORD-1001", "amount_cents": 500, "reason": "x"})
    llm = ScriptedLLM([llm_response(refund, model=MODEL), reply_call("Sorry, that was declined.")], model=MODEL)
    client, db = make_client(llm)
    with client:
        alice, admin = login(client, "alice"), login(client, "admin")
        aid = client.post("/v1/chat", json={"message": "refund"}, headers=alice).json()["pending_approval_ids"][0]
        client.post(f"/v1/approvals/{aid}/decision", json={"approve": False, "note": "policy"}, headers=admin)
        assert sqlite3.connect(db).execute("select count(*) from refunds").fetchone()[0] == 0


def test_chat_rate_limit_and_usage(make_client):
    llm = ScriptedLLM([reply_call("hi", "other"), reply_call("hi", "other")], model=MODEL)
    client, _ = make_client(llm, rate_limit_chat_per_min=2)
    with client:
        h = login(client, "alice")
        assert client.post("/v1/chat", json={"message": "a"}, headers=h).status_code == 200
        assert client.post("/v1/chat", json={"message": "b"}, headers=h).status_code == 200
        limited = client.post("/v1/chat", json={"message": "c"}, headers=h)
        assert limited.status_code == 429 and "retry-after" in limited.headers
        usage = client.get("/v1/admin/usage", headers=login(client, "admin")).json()
        assert usage[0]["runs"] == 2


def test_daily_budget_blocks_further_chats(make_client):
    llm = ScriptedLLM([llm_response(tool_use("submit_reply", {"message": "hi", "intent": "other", "confidence": 1}),
                                    tokens=(1_000_000, 0), model=MODEL)], model=MODEL)
    client, _ = make_client(llm, daily_user_budget_usd=1.0, run_budget_usd=10.0)
    with client:
        h = login(client, "alice")
        assert client.post("/v1/chat", json={"message": "a"}, headers=h).status_code == 200  # costs $3
        assert client.post("/v1/chat", json={"message": "b"}, headers=h).status_code == 429
