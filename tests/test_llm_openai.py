"""Translation layer for DeepSeek/OpenAI-compatible APIs. No network: _post is stubbed."""

import json

from app.core.agent import RunStatus, SupportAgent
from app.core.llm_openai import OpenAICompatLLM, parse_response, to_openai_messages, to_openai_tools
from app.core.tools import build_registry


def test_tools_are_converted():
    out = to_openai_tools([{"name": "t", "description": "d", "input_schema": {"type": "object"}}])
    assert out == [{"type": "function", "function": {"name": "t", "description": "d", "parameters": {"type": "object"}}}]


def test_messages_roundtrip_tool_calls_and_results():
    msgs = [
        {"role": "user", "content": "where is ORD-1002?"},
        {"role": "assistant", "content": [
            {"type": "text", "text": "checking"},
            {"type": "tool_use", "id": "c1", "name": "lookup_order", "input": {"order_id": "ORD-1002"}},
            {"type": "tool_use", "id": "c2", "name": "get_shipment_status", "input": {"order_id": "ORD-1002"}},
        ]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "c1", "content": '{"found": true}', "is_error": False},
            {"type": "tool_result", "tool_use_id": "c2", "content": "boom", "is_error": True},
        ]},
    ]
    out = to_openai_messages("SYS", msgs)
    assert out[0] == {"role": "system", "content": "SYS"}
    assert out[2]["tool_calls"][1]["id"] == "c2"
    assert json.loads(out[2]["tool_calls"][0]["function"]["arguments"]) == {"order_id": "ORD-1002"}
    assert [m["role"] for m in out[3:]] == ["tool", "tool"]  # one tool message per result, order kept
    assert out[3]["tool_call_id"] == "c1" and out[4]["content"] == "ERROR: boom"


def test_parse_response_and_bad_json_arguments():
    data = {"choices": [{"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": [
        {"id": "a", "type": "function", "function": {"name": "lookup_order", "arguments": '{"order_id": "X"}'}},
        {"id": "b", "type": "function", "function": {"name": "submit_reply", "arguments": "{not json"}},
    ]}}], "usage": {"prompt_tokens": 12, "completion_tokens": 7}}
    r = parse_response(data, "deepseek-chat", 5.0)
    assert r.usage.input_tokens == 12 and r.usage.output_tokens == 7 and r.stop_reason == "tool_use"
    assert r.content[0]["input"] == {"order_id": "X"}
    assert "_unparseable_arguments" in r.content[1]["input"]  # will fail validation and be retried


class FakeDeepSeek(OpenAICompatLLM):
    def __init__(self, replies):
        super().__init__("k", "deepseek-chat")
        self.replies, self.payloads = list(replies), []

    async def _post(self, payload):
        self.payloads.append(json.loads(json.dumps(payload)))
        return self.replies.pop(0)


def _call(name, args, cid):
    return {"choices": [{"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": [
        {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20}}


def test_agent_runs_end_to_end_on_the_openai_adapter(run, ctx):
    llm = FakeDeepSeek([
        _call("lookup_order", {"order_id": "ORD-1002"}, "c1"),
        _call("submit_reply", {"message": "On its way.", "intent": "shipping", "confidence": 0.9}, "c2"),
    ])
    res = run(SupportAgent(llm, build_registry()).run(ctx, [], "where is ORD-1002?"))
    assert res.status is RunStatus.COMPLETED and res.reply.intent == "shipping"
    # the second request must contain the assistant tool_call followed by its tool result
    roles = [m["role"] for m in llm.payloads[1]["messages"]]
    assert roles == ["system", "user", "assistant", "tool"]
    assert "USB-C Hub" in llm.payloads[1]["messages"][3]["content"]
