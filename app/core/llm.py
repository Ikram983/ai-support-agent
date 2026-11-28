"""LLM port + adapters: a real Anthropic client (with retries) and a scripted fake for tests/evals."""

from __future__ import annotations

import copy
import itertools
import time
from collections.abc import Callable
from typing import Any, Protocol

from .retry import retry_async
from .types import LLMResponse, Usage


class LLM(Protocol):
    model: str

    async def complete(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_tokens: int,
    ) -> LLMResponse: ...


class AnthropicLLM:
    """Thin adapter over the Anthropic Messages API. SDK retries are disabled; ours are visible + tested."""

    def __init__(self, api_key: str, model: str, *, timeout_s: float = 30.0, attempts: int = 3):
        import anthropic  # lazy: core tests don't need the SDK

        self._client = anthropic.AsyncAnthropic(api_key=api_key, max_retries=0, timeout=timeout_s)
        self.model = model
        self._attempts = attempts

    async def complete(self, *, system, messages, tools, max_tokens) -> LLMResponse:
        async def call():
            return await self._client.messages.create(
                model=self.model, system=system, messages=messages, tools=tools, max_tokens=max_tokens
            )

        t0 = time.perf_counter()
        resp = await retry_async(call, attempts=self._attempts)
        blocks: list[dict[str, Any]] = []
        for b in resp.content:
            if b.type == "text":
                blocks.append({"type": "text", "text": b.text})
            elif b.type == "tool_use":
                blocks.append({"type": "tool_use", "id": b.id, "name": b.name, "input": b.input})
        return LLMResponse(
            content=blocks,
            stop_reason=resp.stop_reason or "end_turn",
            usage=Usage(resp.usage.input_tokens, resp.usage.output_tokens),
            model=resp.model,
            latency_ms=(time.perf_counter() - t0) * 1000,
        )


# ---------------------------------------------------------------- test doubles

_ids = itertools.count(1)


def tool_use(name: str, input: dict[str, Any], id: str | None = None) -> dict[str, Any]:
    return {"type": "tool_use", "id": id or f"toolu_{next(_ids):04d}", "name": name, "input": input}


def text(t: str) -> dict[str, Any]:
    return {"type": "text", "text": t}


def llm_response(*blocks: dict[str, Any], tokens: tuple[int, int] = (100, 50), model: str = "scripted") -> LLMResponse:
    return LLMResponse(
        content=list(blocks),
        stop_reason="tool_use" if any(b["type"] == "tool_use" for b in blocks) else "end_turn",
        usage=Usage(*tokens),
        model=model,
        latency_ms=1.0,
    )


class ScriptedLLM:
    """Returns pre-scripted responses in order and records every call. Deterministic, free, fast."""

    def __init__(self, script: list[LLMResponse | Callable[[list[dict[str, Any]]], LLMResponse]], model: str = "scripted"):
        self.script = list(script)
        self.model = model
        self.calls: list[dict[str, Any]] = []

    async def complete(self, *, system, messages, tools, max_tokens) -> LLMResponse:
        self.calls.append({"messages": copy.deepcopy(messages), "tools": [t["name"] for t in tools]})
        if not self.script:
            raise AssertionError("ScriptedLLM ran out of scripted responses")
        item = self.script.pop(0)
        return item(messages) if callable(item) else item
