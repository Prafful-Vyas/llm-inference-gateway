"""A fake OpenAI-compatible backend with controllable latency and failures, used by the
tests and to measure the gateway's own overhead without a GPU.
Run: uvicorn gateway.mock_llm:app --port 9001   (MOCK_TTFT_MS, MOCK_TPOT_MS env vars)"""

import asyncio
import json
import os
import time
from dataclasses import dataclass

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse


@dataclass
class Behaviour:
    ttft_ms: float = 0.0     # delay before the first token
    tpot_ms: float = 0.0     # delay per output token
    fail_status: int = 0     # respond with this status instead of tokens
    fail_mid_stream_after: int = 0  # drop the connection after N tokens
    reply: str | None = None  # fixed non-streamed reply text (e.g. invalid JSON for the E3 tests)
    tokenize_scale: int = 1   # multiplies /tokenize counts, to prove routing used the real tokenizer
    calls: int = 0


def create_mock(name: str = "mock", behaviour: Behaviour | None = None) -> FastAPI:
    app = FastAPI()
    b = app.state.behaviour = behaviour or Behaviour(
        ttft_ms=float(os.getenv("MOCK_TTFT_MS", "0")), tpot_ms=float(os.getenv("MOCK_TPOT_MS", "0")))

    @app.post("/tokenize")
    async def tokenize(request: Request):
        body = await request.json()
        text = body.get("prompt") or "".join(str(m.get("content", "")) for m in body.get("messages", []))
        return {"count": len(text) // 4 * b.tokenize_scale}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        b.calls += 1
        body = await request.json()
        if b.fail_status:
            return JSONResponse({"error": {"message": "injected failure"}}, status_code=b.fail_status)
        n = int(body.get("max_tokens") or 16)
        prompt_tokens = sum(len(str(m.get("content", ""))) for m in body["messages"]) // 4
        usage = {"prompt_tokens": prompt_tokens, "completion_tokens": n, "total_tokens": prompt_tokens + n}
        base = {"id": f"cmpl-{b.calls}", "created": int(time.time()), "model": body["model"]}

        if not body.get("stream"):
            await asyncio.sleep((b.ttft_ms + b.tpot_ms * n) / 1000)
            text = b.reply if b.reply is not None else " ".join(f"{name}{i}" for i in range(n))
            return {**base, "object": "chat.completion", "usage": usage, "choices": [
                {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "length"}]}

        async def tokens():
            await asyncio.sleep(b.ttft_ms / 1000)
            for i in range(n):
                if b.fail_mid_stream_after and i == b.fail_mid_stream_after:
                    raise ConnectionResetError("injected mid-stream failure")
                if i:
                    await asyncio.sleep(b.tpot_ms / 1000)
                delta = {"content": f"{name}{i} "} if i else {"role": "assistant", "content": f"{name}{i} "}
                chunk = {**base, "object": "chat.completion.chunk",
                         "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
                yield f"data: {json.dumps(chunk)}\n\n"
            done = {**base, "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]}
            yield f"data: {json.dumps(done)}\n\n"
            if (body.get("stream_options") or {}).get("include_usage"):
                yield f"data: {json.dumps({**base, 'object': 'chat.completion.chunk', 'choices': [], 'usage': usage})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(tokens(), media_type="text/event-stream")

    return app


app = create_mock()
