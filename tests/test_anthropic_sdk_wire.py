"""Runs the escalation adapter through the real `anthropic` SDK with a mock HTTP transport:
proves the SDK accepts and serialises our arguments (beta endpoint, fallbacks, output_config,
cache_control) and that real SDK response objects parse, without calling the paid API."""

import json

import httpx2
import pytest

anthropic = pytest.importorskip("anthropic")

from gateway.anthropic_adapter import to_anthropic, to_openai, usage_of  # noqa: E402

pytestmark = pytest.mark.asyncio
CANNED = {"id": "msg_01", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
          "content": [{"type": "text", "text": "4"}], "stop_reason": "end_turn", "stop_sequence": None,
          "usage": {"input_tokens": 12, "output_tokens": 2, "cache_read_input_tokens": 900,
                    "cache_creation_input_tokens": 0}}


async def test_sdk_serialises_adapter_request_and_parses_response():
    seen = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen["url"], seen["headers"], seen["body"] = str(request.url), dict(request.headers), json.loads(request.content)
        return httpx2.Response(200, json=CANNED)

    client = anthropic.AsyncAnthropic(api_key="test-key", max_retries=0,
                                      http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)))
    kwargs = to_anthropic({"messages": [{"role": "system", "content": "Be terse."},
                                        {"role": "user", "content": "2+2?"}], "temperature": 0.3},
                          model="claude-opus-5-5", max_tokens=64, effort="low", refusal_fallback=True)
    msg = await client.beta.messages.create(**kwargs)

    body = seen["body"]
    assert "/v1/messages" in seen["url"]
    assert "server-side-fallback-2026-07-01" in seen["headers"].get("anthropic-beta", "")
    assert body["fallbacks"] == "default" and body["output_config"] == {"effort": "low"}
    assert body["system"] == [{"type": "text", "text": "Be terse.", "cache_control": {"type": "ephemeral"}}]
    assert "temperature" not in body and body["max_tokens"] == 64

    u = usage_of(msg)
    assert u["prompt_tokens"] == 912 and u["prompt_tokens_details"]["cached_tokens"] == 900
    out = to_openai(msg, "escalation")
    assert out["choices"][0]["message"]["content"] == "4" and out["choices"][0]["finish_reason"] == "stop"
