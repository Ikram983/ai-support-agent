"""Adapter for OpenAI-compatible chat APIs (DeepSeek, and others that copy the format).

Our agent speaks "Anthropic-style" blocks internally. This module translates both directions:
  messages: tool_use / tool_result blocks  <->  assistant.tool_calls / role="tool" messages
  tools:    {name, description, input_schema}  ->  {"type": "function", "function": {..., "parameters"}}
"""

from __future__ import annotations

import json
import time
from typing import Any

from .retry import retry_async
from .types import LLMResponse, Usage


class UpstreamError(Exception):
    """HTTP error from the provider, carrying status_code so retry logic can classify it."""

    def __init__(self, status_code: int, body: str):
        super().__init__(f"upstream returned {status_code}: {body[:200]}")
        self.status_code = status_code


def to_openai_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {"type": "function",
         "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}}
        for t in tools
    ]


def to_openai_messages(system: str, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = [{"role": "system", "content": system}]
    for m in messages:
        content = m["content"]
        if m["role"] == "user":
            if isinstance(content, str):
                out.append({"role": "user", "content": content})
                continue
            for block in content:  # tool results -> one "tool" message each, in order
                if block.get("type") == "tool_result":
                    body = block["content"] if isinstance(block["content"], str) else json.dumps(block["content"])
                    if block.get("is_error"):
                        body = "ERROR: " + body
                    out.append({"role": "tool", "tool_call_id": block["tool_use_id"], "content": body})
                elif block.get("type") == "text":
                    out.append({"role": "user", "content": block["text"]})
        else:
            if isinstance(content, str):
                out.append({"role": "assistant", "content": content})
                continue
            text = "\n".join(b["text"] for b in content if b.get("type") == "text")
            calls = [
                {"id": b["id"], "type": "function",
                 "function": {"name": b["name"], "arguments": json.dumps(b.get("input") or {})}}
                for b in content if b.get("type") == "tool_use"
            ]
            msg: dict[str, Any] = {"role": "assistant", "content": text or None}
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
    return out


def parse_response(data: dict[str, Any], model: str, latency_ms: float) -> LLMResponse:
    choice = data["choices"][0]
    msg = choice["message"]
    blocks: list[dict[str, Any]] = []
    if msg.get("content"):
        blocks.append({"type": "text", "text": msg["content"]})
    for call in msg.get("tool_calls") or []:
        raw = call["function"].get("arguments") or "{}"
        try:
            args = json.loads(raw)
            if not isinstance(args, dict):
                raise ValueError
        except ValueError:
            args = {"_unparseable_arguments": raw[:500]}  # fails schema validation -> model is told and retries
        blocks.append({"type": "tool_use", "id": call["id"], "name": call["function"]["name"], "input": args})
    usage = data.get("usage") or {}
    return LLMResponse(
        content=blocks,
        stop_reason="tool_use" if any(b["type"] == "tool_use" for b in blocks) else (choice.get("finish_reason") or "stop"),
        usage=Usage(usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)),
        model=model,
        latency_ms=latency_ms,
    )


class OpenAICompatLLM:
    def __init__(self, api_key: str, model: str, *, base_url: str = "https://api.deepseek.com",
                 timeout_s: float = 60.0, attempts: int = 3):
        self._key, self.model, self._base, self._timeout, self._attempts = api_key, model, base_url.rstrip("/"), timeout_s, attempts

    async def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        import httpx

        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                resp = await client.post(f"{self._base}/chat/completions", json=payload,
                                         headers={"Authorization": f"Bearer {self._key}"})
        except httpx.TimeoutException as exc:
            raise TimeoutError(str(exc)) from exc
        except httpx.TransportError as exc:
            raise ConnectionError(str(exc)) from exc
        if resp.status_code >= 400:
            raise UpstreamError(resp.status_code, resp.text)
        return resp.json()

    async def complete(self, *, system, messages, tools, max_tokens) -> LLMResponse:
        payload = {
            "model": self.model,
            "messages": to_openai_messages(system, messages),
            "tools": to_openai_tools(tools),
            "max_tokens": max_tokens,
        }
        t0 = time.perf_counter()
        data = await retry_async(lambda: self._post(payload), attempts=self._attempts)
        return parse_response(data, self.model, (time.perf_counter() - t0) * 1000)
