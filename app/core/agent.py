"""The agent loop: LLM decides tools -> we validate, authorize, execute -> structured final reply.

State machine
    run(): LLM picks tool calls
        - safe tools execute immediately, then the loop continues
        - a sensitive tool pauses the run: AWAITING_APPROVAL (state saved, nothing executed)
    resume(decisions): approved -> execute / rejected -> tell the model, then the loop continues
    submit_reply (validated against AgentReply) -> COMPLETED
    any guard trips (max steps, cost cap, LLM outage) -> FAILED with a safe fallback reply
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from pydantic import ValidationError

from .cost import Price, estimate_cost
from .llm import LLM
from .prompts import SYSTEM_PROMPT
from .schemas import AgentReply
from .tools import Tool, ToolContext, ToolRegistry
from .types import LLMResponse, Usage

log = logging.getLogger("agent")

SUBMIT_REPLY = "submit_reply"
MAX_RESULT_CHARS = 6000

FALLBACK_REPLY = AgentReply(
    message="Sorry, I ran into a problem and couldn't finish that. I've flagged this conversation "
    "for a human teammate who will follow up.",
    intent="other",
    confidence=0.0,
    needs_human=True,
)


class RunStatus(str, Enum):
    COMPLETED = "completed"
    AWAITING_APPROVAL = "awaiting_approval"
    FAILED = "failed"


@dataclass
class TraceStep:
    kind: str  # llm | tool | validate | approval
    name: str
    ok: bool
    latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class PendingCall:
    tool_use_id: str
    name: str
    args: dict[str, Any]


@dataclass
class RunState:
    """Everything needed to resume a paused run later (JSON-serializable, stored in the DB)."""

    messages: list[dict[str, Any]]
    order: list[str]  # tool_use ids of the last assistant turn, in order
    results: dict[str, dict[str, Any]]  # tool_use_id -> tool_result block already produced
    pending: list[PendingCall]
    step: int

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RunState:
        return cls(
            messages=d["messages"],
            order=d["order"],
            results=d["results"],
            pending=[PendingCall(**p) for p in d["pending"]],
            step=d["step"],
        )


@dataclass
class Decision:
    approved: bool
    by: str
    note: str | None = None


@dataclass
class AgentResult:
    status: RunStatus
    reply: AgentReply | None
    state: RunState | None
    trace: list[TraceStep]
    usage: Usage
    cost_usd: float
    error: str | None = None

    @property
    def pending(self) -> list[PendingCall]:
        return self.state.pending if self.state else []


class _Acc:
    def __init__(self) -> None:
        self.trace: list[TraceStep] = []
        self.usage = Usage()
        self.cost = 0.0


def normalize_history(msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge consecutive same-role turns and make sure the list starts with a user turn."""
    out: list[dict[str, Any]] = []
    for m in msgs:
        if out and out[-1]["role"] == m["role"]:
            out[-1] = {"role": m["role"], "content": f"{out[-1]['content']}\n\n{m['content']}"}
        else:
            out.append({"role": m["role"], "content": m["content"]})
    while out and out[0]["role"] != "user":
        out.pop(0)
    return out


def reply_tool_schema() -> dict[str, Any]:
    return {
        "name": SUBMIT_REPLY,
        "description": "Deliver the final structured reply to the customer. Call once, on its own, when "
        "you have everything you need.",
        "input_schema": AgentReply.model_json_schema(),
    }


def _err(tool_use_id: str, message: str) -> dict[str, Any]:
    return {"type": "tool_result", "tool_use_id": tool_use_id, "content": message, "is_error": True}


def _short(e: ValidationError) -> str:
    return "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()[:5])


class SupportAgent:
    def __init__(
        self,
        llm: LLM,
        registry: ToolRegistry,
        *,
        system_prompt: str = SYSTEM_PROMPT,
        prices: dict[str, Price] | None = None,
        max_steps: int = 8,
        max_tokens: int = 1024,
        max_cost_usd: float = 0.25,
        tool_timeout_s: float = 15.0,
    ):
        self.llm = llm
        self.registry = registry
        self.system_prompt = system_prompt
        self.prices = prices
        self.max_steps = max_steps
        self.max_tokens = max_tokens
        self.max_cost_usd = max_cost_usd
        self.tool_timeout_s = tool_timeout_s
        self._tool_schemas = registry.schemas() + [reply_tool_schema()]

    # ------------------------------------------------------------------ public API

    async def run(self, ctx: ToolContext, history: list[dict[str, Any]], user_message: str) -> AgentResult:
        messages = normalize_history([*history, {"role": "user", "content": user_message}])
        return await self._loop(ctx, messages, 0, _Acc())

    async def resume(self, ctx: ToolContext, state: RunState, decisions: dict[str, Decision]) -> AgentResult:
        acc = _Acc()
        messages = list(state.messages)
        results = dict(state.results)
        for p in state.pending:
            decision = decisions.get(p.tool_use_id)
            if decision is None:
                raise ValueError(f"missing decision for {p.tool_use_id}")
            if decision.approved:
                tool = self.registry.get(p.name)
                assert tool is not None
                args = tool.args_model.model_validate(p.args)  # re-validate: never trust stored state blindly
                acc.trace.append(TraceStep("approval", p.name, True, 0.0, detail={"decision": "approved", "by": decision.by}))
                run_ctx = dataclasses.replace(ctx, approved_by=decision.by)
                results[p.tool_use_id] = await self._call_tool(run_ctx, tool, args, p.tool_use_id, acc)
            else:
                acc.trace.append(TraceStep("approval", p.name, True, 0.0, detail={"decision": "rejected", "by": decision.by}))
                note = f" Reviewer note: {decision.note}" if decision.note else ""
                results[p.tool_use_id] = _err(
                    p.tool_use_id,
                    "A human reviewer REJECTED this action; nothing was changed." + note +
                    " Do not retry it. Tell the customer kindly and explain what they can do next.",
                )
        messages.append(self._results_message(state.order, results))
        return await self._loop(ctx, messages, state.step, acc)

    # ------------------------------------------------------------------ internals

    async def _loop(self, ctx: ToolContext, messages: list[dict[str, Any]], step: int, acc: _Acc) -> AgentResult:
        while step < self.max_steps:
            step += 1
            try:
                resp: LLMResponse = await self.llm.complete(
                    system=self.system_prompt, messages=messages, tools=self._tool_schemas,
                    max_tokens=self.max_tokens,
                )
            except Exception as exc:
                log.exception("llm_call_failed")
                acc.trace.append(TraceStep("llm", getattr(self.llm, "model", "?"), False, 0.0,
                                           detail={"error": type(exc).__name__}))
                return self._fail(acc, f"llm_error:{type(exc).__name__}")

            cost = estimate_cost(resp.model, resp.usage, self.prices)
            acc.usage.add(resp.usage)
            acc.cost += cost
            uses = [b for b in resp.content if b.get("type") == "tool_use"]
            acc.trace.append(TraceStep(
                "llm", resp.model, True, resp.latency_ms, resp.usage.input_tokens, resp.usage.output_tokens,
                cost, {"stop_reason": resp.stop_reason, "tools": [u["name"] for u in uses]},
            ))
            if acc.cost > self.max_cost_usd:
                return self._fail(acc, "cost_cap_exceeded")

            messages.append({"role": "assistant", "content": resp.content})
            if not uses:
                messages.append({"role": "user", "content": "Reply to the customer by calling the submit_reply tool."})
                continue

            outcome = await self._execute_turn(ctx, uses, messages, step, acc)
            if outcome is not None:
                return outcome
        return self._fail(acc, "max_steps_exceeded")

    async def _execute_turn(
        self, ctx: ToolContext, uses: list[dict[str, Any]], messages: list[dict[str, Any]], step: int, acc: _Acc
    ) -> AgentResult | None:
        order = [u["id"] for u in uses]
        results: dict[str, dict[str, Any]] = {}
        pending: list[PendingCall] = []

        for u in uses:
            uid, name, raw = u["id"], u["name"], u.get("input") or {}

            if name == SUBMIT_REPLY:
                if len(uses) > 1:
                    results[uid] = _err(uid, "submit_reply must be called on its own, after all other tool results are in.")
                    continue
                try:
                    reply = AgentReply.model_validate(raw)
                except ValidationError as e:
                    acc.trace.append(TraceStep("validate", SUBMIT_REPLY, False, 0.0, detail={"errors": _short(e)}))
                    results[uid] = _err(uid, f"Invalid reply: {_short(e)}. Fix it and call submit_reply again.")
                    continue
                acc.trace.append(TraceStep("validate", SUBMIT_REPLY, True, 0.0))
                return AgentResult(RunStatus.COMPLETED, reply, None, acc.trace, acc.usage, acc.cost)

            tool = self.registry.get(name)
            if tool is None:
                results[uid] = _err(uid, f"Unknown tool '{name}'. Available: {', '.join(self.registry.names())}.")
                continue
            try:
                args = tool.args_model.model_validate(raw)
            except ValidationError as e:
                results[uid] = _err(uid, f"Invalid arguments: {_short(e)}")
                continue

            if tool.needs_approval(args):
                pending.append(PendingCall(uid, name, args.model_dump()))
                acc.trace.append(TraceStep("approval", name, True, 0.0, detail={"decision": "requested", "args": args.model_dump()}))
                continue

            # Sensitive tool allowed by policy (e.g. under the auto-approve limit): the runner grants it explicitly.
            run_ctx = dataclasses.replace(ctx, approved_by="policy:auto") if tool.sensitive else ctx
            results[uid] = await self._call_tool(run_ctx, tool, args, uid, acc)

        if pending:
            state = RunState(messages=messages, order=order, results=results, pending=pending, step=step)
            return AgentResult(RunStatus.AWAITING_APPROVAL, None, state, acc.trace, acc.usage, acc.cost)

        messages.append(self._results_message(order, results))
        return None

    async def _call_tool(self, ctx: ToolContext, tool: Tool, args: Any, uid: str, acc: _Acc) -> dict[str, Any]:
        t0 = time.perf_counter()
        ok = True
        try:
            out = await asyncio.wait_for(tool.handler(ctx, args), self.tool_timeout_s)
            content = json.dumps(out, default=str)
        except Exception as exc:  # isolate tool failures: the model gets a safe message, we log the detail
            ok = False
            log.exception("tool_failed", extra={"tool": tool.name})
            content = json.dumps({"error": "tool_failed", "message": f"{tool.name} could not complete ({type(exc).__name__})."})
        acc.trace.append(TraceStep("tool", tool.name, ok, (time.perf_counter() - t0) * 1000,
                                   detail={"args": args.model_dump()}))
        if len(content) > MAX_RESULT_CHARS:
            content = content[:MAX_RESULT_CHARS] + "...[truncated]"
        return {"type": "tool_result", "tool_use_id": uid, "content": content, "is_error": not ok}

    @staticmethod
    def _results_message(order: list[str], results: dict[str, dict[str, Any]]) -> dict[str, Any]:
        return {"role": "user", "content": [results[uid] for uid in order]}

    @staticmethod
    def _fail(acc: _Acc, code: str) -> AgentResult:
        log.error("agent_run_failed", extra={"reason": code})
        return AgentResult(RunStatus.FAILED, FALLBACK_REPLY, None, acc.trace, acc.usage, acc.cost, error=code)
