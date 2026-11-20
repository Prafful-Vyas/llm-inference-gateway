"""OpenAI-compatible inference gateway: /v1/chat/completions in front of vLLM, SGLang,
TensorRT-LLM or Ollama backends, with routing, failover, admission control and metrics.

Failover is only attempted before the first token reaches the client; once a stream has
started, a backend error ends it with an error event (replaying would duplicate text)."""

import json
import os
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from gateway.config import Config, load
from gateway.metrics import Metrics
from gateway.router import BackendState, Decision, Router


class SSEReader:
    """Splits a backend's server-sent-event stream into `data:` lines, working on raw bytes
    (no per-line decoding) and returning everything that arrived in one network read together."""

    def __init__(self, resp: httpx.Response):
        self.chunks = resp.aiter_bytes()
        self.buf = b""

    async def next_batch(self) -> list[bytes] | None:
        while True:
            try:
                chunk = await anext(self.chunks)
            except StopAsyncIteration:
                rest, self.buf = self.buf.strip(), b""
                return [rest] if rest.startswith(b"data:") else None
            self.buf += chunk
            *lines, self.buf = self.buf.split(b"\n")
            batch = [line.rstrip(b"\r") for line in lines if line.startswith(b"data:")]
            if batch:
                return batch


def _error(status: int, message: str, kind: str, headers: dict | None = None) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": kind}}, status_code=status, headers=headers)


def create_app(config: Config, transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    router = Router(config)
    metrics = Metrics()
    client = httpx.AsyncClient(transport=transport, timeout=None,
                               limits=httpx.Limits(max_connections=1000, max_keepalive_connections=200))

    @asynccontextmanager
    async def lifespan(_):
        yield
        await client.aclose()

    app = FastAPI(title="LLM inference gateway", lifespan=lifespan)
    app.state.router, app.state.metrics = router, metrics

    def record(s: BackendState, model: str, ok: bool, started: float, usage: dict | None) -> None:
        name = s.spec.name
        router.release(s, ok)
        metrics.inflight.labels(name).set(s.inflight)
        metrics.requests.labels(model, name, "ok" if ok else "error").inc()
        metrics.duration.labels(name).observe(time.perf_counter() - started)
        if usage:
            p, c = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
            metrics.tokens.labels(name, "prompt").inc(p)
            metrics.tokens.labels(name, "completion").inc(c)
            metrics.cost.labels(name).inc((p * s.spec.cost.input_per_1m + c * s.spec.cost.output_per_1m) / 1e6)

    def start(s: BackendState) -> float:
        router.acquire(s)
        metrics.inflight.labels(s.spec.name).set(s.inflight)
        return time.perf_counter()

    def route_headers(d: Decision, s: BackendState) -> dict:
        return {"x-gateway-model": d.model, "x-gateway-backend": s.spec.name, "x-gateway-route-reason": d.reason}

    async def try_unary(s: BackendState, body: dict, d: Decision) -> Response | None:
        started = start(s)
        try:
            r = await client.post(f"{s.spec.url}/chat/completions", json={**body, "model": s.spec.model},
                                  timeout=s.spec.timeout_s)
        except httpx.HTTPError:
            record(s, d.model, False, started, None)
            return None
        if r.status_code >= 500 or r.status_code == 429:
            record(s, d.model, r.status_code == 429, started, None)  # overload is not a health failure
            return None
        if r.status_code >= 400:  # the request itself is bad: retrying elsewhere would not help
            record(s, d.model, True, started, None)
            return Response(r.content, r.status_code, media_type="application/json")
        data = r.json()
        record(s, d.model, True, started, data.get("usage"))
        return JSONResponse({**data, "model": d.model}, headers=route_headers(d, s))

    async def try_stream(s: BackendState, body: dict, d: Decision) -> Response | None:
        client_wants_usage = bool((body.get("stream_options") or {}).get("include_usage"))
        payload = {**body, "model": s.spec.model, "stream_options": {"include_usage": True}}
        started = start(s)
        timeout = httpx.Timeout(s.spec.timeout_s, read=s.spec.first_token_timeout_s)
        try:
            resp = await client.send(client.build_request("POST", f"{s.spec.url}/chat/completions",
                                                          json=payload, timeout=timeout), stream=True)
        except httpx.HTTPError:
            record(s, d.model, False, started, None)
            return None
        if resp.status_code != 200:
            content = await resp.aread()
            await resp.aclose()
            retry = resp.status_code >= 500 or resp.status_code == 429
            record(s, d.model, not (resp.status_code >= 500), started, None)
            return None if retry else Response(content, resp.status_code, media_type="application/json")

        reader = SSEReader(resp)
        try:
            first = await reader.next_batch()
        except httpx.HTTPError:
            first = None
        if first is None:
            await resp.aclose()
            record(s, d.model, False, started, None)
            return None
        metrics.ttft.labels(s.spec.name).observe(time.perf_counter() - started)

        async def relay():
            ok, usage, last = True, None, time.perf_counter()
            itl = metrics.itl.labels(s.spec.name)

            def handle(line: bytes) -> bytes | None:
                nonlocal usage, last
                if line.endswith(b"[DONE]"):
                    return line
                if b'"usage"' in line:  # only the (usually final) usage chunk is parsed: keeps the hot path cheap
                    try:
                        chunk = json.loads(line[5:])
                    except ValueError:
                        return line
                    if chunk.get("usage"):
                        usage = chunk["usage"]
                        if not chunk.get("choices"):
                            return line if client_wants_usage else None  # usage-only chunk
                now = time.perf_counter()
                itl.observe(now - last)
                last = now
                return line

            batch = first
            try:
                while batch is not None:
                    # one write per network read, however many events it carried
                    out = [b for b in map(handle, batch) if b is not None]
                    if out:
                        yield b"\n\n".join(out) + b"\n\n"
                    batch = await reader.next_batch()
            except httpx.HTTPError as e:
                ok = False
                err = {"error": {"message": f"backend stream failed: {type(e).__name__}", "type": "backend_error"}}
                yield f"data: {json.dumps(err)}\n\n".encode()
            finally:
                await resp.aclose()
                record(s, d.model, ok, started, usage)

        return StreamingResponse(relay(), media_type="text/event-stream", headers=route_headers(d, s))

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        try:
            body = await request.json()
        except ValueError:
            return _error(400, "body must be JSON", "invalid_request_error")
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            return _error(400, "messages must be a non-empty list", "invalid_request_error")
        try:
            d = router.decide(body.get("model", config.auto_model), messages, dict(request.headers))
        except KeyError as e:
            return _error(404, f"unknown model {e.args[0]!r}", "model_not_found")
        metrics.routes.labels(d.model, d.reason).inc()

        if not d.candidates:
            # Distinguish "all busy" (client should back off and retry) from "all down".
            busy = any(s.inflight >= s.spec.max_inflight for s in router.states.values()
                       if s.spec.name in config.models[d.model])
            metrics.rejected.labels("saturated" if busy else "unavailable").inc()
            return (_error(429, "all replicas are at capacity", "rate_limit_error", {"Retry-After": "1"}) if busy
                    else _error(503, "no healthy backend", "service_unavailable"))

        attempt = try_stream if body.get("stream") else try_unary
        previous = None
        for s in d.candidates:
            if not s.available(time.monotonic()):
                continue
            if previous:
                metrics.fallbacks.labels(previous, s.spec.name).inc()
            previous = s.spec.name
            if (result := await attempt(s, body, d)) is not None:
                return result
        metrics.rejected.labels("all_failed").inc()
        return _error(502, "every candidate backend failed", "backend_error")

    @app.get("/v1/models")
    def models():
        names = [config.auto_model, *config.models]
        return {"object": "list", "data": [{"id": n, "object": "model", "owned_by": "gateway"} for n in names]}

    @app.get("/admin/backends")
    def backends():
        return [{"name": s.spec.name, "url": s.spec.url, "model": s.spec.model, "inflight": s.inflight,
                 "max_inflight": s.spec.max_inflight, "consecutive_failures": s.failures,
                 "circuit_open": s.circuit_open} for s in router.states.values()]

    @app.get("/health")
    def health():
        up = [s.spec.name for s in router.states.values() if not s.circuit_open]
        return JSONResponse({"status": "ok" if up else "degraded", "healthy_backends": up}, 200 if up else 503)

    @app.get("/metrics")
    def prometheus():
        for s in router.states.values():
            metrics.circuit_open.labels(s.spec.name).set(int(s.circuit_open))
            metrics.inflight.labels(s.spec.name).set(s.inflight)
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    return app


def create_app_from_env() -> FastAPI:
    """uvicorn gateway.app:create_app_from_env --factory"""
    return create_app(load(os.getenv("GATEWAY_CONFIG", "configs/local-ollama.yaml")))
