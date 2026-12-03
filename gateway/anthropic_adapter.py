"""Translates OpenAI chat requests to the Anthropic Messages API and responses back.

Uses the official `anthropic` SDK (beta endpoint, for server-side refusal fallbacks). Notes:
  * system messages move to the top-level `system` field, marked with cache_control so repeated
    escalations with the same system prompt read it from Claude's prompt cache;
  * temperature/top_p are not sent (current models reject sampling parameters);
  * thinking can't be turned off on Claude Opus 5.5, so latency/cost is steered with output_config.effort;
  * stop_reason "refusal" is surfaced as finish_reason "content_filter".
"""

import json
import time
import uuid

FINISH = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length", "refusal": "content_filter",
          "tool_use": "tool_calls", "pause_turn": "length"}


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type", "text") == "text")
    return ""


def to_anthropic(body: dict, *, model: str, max_tokens: int, effort: str | None, refusal_fallback: bool) -> dict:
    system_parts, msgs = [], []
    for m in body["messages"]:
        role, text = m.get("role"), _text(m.get("content"))
        if role in ("system", "developer"):
            system_parts.append(text)
            continue
        role = "assistant" if role == "assistant" else "user"  # tool/function results become user text
        if msgs and msgs[-1]["role"] == role:
            msgs[-1]["content"] += "\n\n" + text
        else:
            msgs.append({"role": role, "content": text})
    if not msgs or msgs[0]["role"] != "user":
        msgs.insert(0, {"role": "user", "content": "(continue)"})
    rf = (body.get("response_format") or {}).get("type")
    if rf in ("json_object", "json_schema"):
        schema = (body.get("response_format") or {}).get("json_schema", {}).get("schema")
        system_parts.append("Reply with only a valid JSON object" +
                            (f" matching this JSON schema: {json.dumps(schema)}" if schema else "") + ".")
    kwargs = {"model": model, "max_tokens": max_tokens, "messages": msgs}
    if system_parts:
        kwargs["system"] = [{"type": "text", "text": "\n\n".join(system_parts), "cache_control": {"type": "ephemeral"}}]
    if effort:
        kwargs["output_config"] = {"effort": effort}
    if refusal_fallback:
        kwargs["betas"] = ["server-side-fallback-2026-07-01"]
        kwargs["fallbacks"] = "default"
    return kwargs


def usage_of(message) -> dict:
    u = message.usage
    read = getattr(u, "cache_read_input_tokens", 0) or 0
    write = getattr(u, "cache_creation_input_tokens", 0) or 0
    fresh = getattr(u, "input_tokens", 0) or 0
    out = getattr(u, "output_tokens", 0) or 0
    return {"prompt_tokens": fresh + read + write, "completion_tokens": out, "total_tokens": fresh + read + write + out,
            "prompt_tokens_details": {"cached_tokens": read}, "_fresh": fresh, "_cache_write": write}


def message_text(message) -> str:
    return "".join(b.text for b in message.content if getattr(b, "type", None) == "text")


def to_openai(message, public_model: str) -> dict:
    usage = usage_of(message)
    return {"id": f"chatcmpl-{uuid.uuid4().hex[:24]}", "object": "chat.completion", "created": int(time.time()),
            "model": public_model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": message_text(message)},
                         "finish_reason": FINISH.get(message.stop_reason, "stop")}],
            "usage": {k: v for k, v in usage.items() if not k.startswith("_")}}


def chunk(cid: str, public_model: str, delta: dict | None = None, finish: str | None = None,
          usage: dict | None = None) -> bytes:
    data = {"id": cid, "object": "chat.completion.chunk", "created": int(time.time()), "model": public_model,
            "choices": [] if usage is not None and delta is None else
            [{"index": 0, "delta": delta or {}, "finish_reason": finish}]}
    if usage is not None:
        data["usage"] = {k: v for k, v in usage.items() if not k.startswith("_")}
    return f"data: {json.dumps(data)}\n\n".encode()
