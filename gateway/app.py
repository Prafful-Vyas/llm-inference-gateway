"""OpenAI-compatible inference gateway: /v1/chat/completions in front of vLLM, SGLang,
TensorRT-LLM or Ollama backends, with routing, failover, admission control, metering, an
optional capped escalation path to a commercial API, and a per-request decision log.

Failover is only attempted before the first token reaches the client; once a stream has
started, a backend error ends it with an error event (replaying would duplicate text)."""

import json
import os
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field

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


@dataclass
class RequestLog:
    """One line of the decision log (projects 04, 05, 09)."""
    request_id: str
    request_class: str
    requested_model: str
    stream: bool
    model: str | None = None
    route_reason: str | None = None
    backend: str | None = None
    attempts: list[str] = field(default_factory=list)
    escalation: str | None = None          # "E1:ok", "E2:daily_usd_cap", ...
    status: str = "pending"
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    ttft_s: float | None = None
    e2e_s: float | None = None
    t: float = field(default_factory=time.time)


def _error(status: int, message: str, kind: str, headers: dict | None = None) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": kind}}, status_code=status, headers=headers)


def _valid_json(text: str | None) -> bool:
    try:
        json.loads((text or "").strip().removeprefix("```json").removeprefix("```").removesuffix("```"))
        return True
    except ValueError:
        return False


def create_app(config: Config, transport: httpx.AsyncBaseTransport | None = None, anthropic_client=None) -> FastAPI:
    router = Router(config)
    metrics = Metrics()
    client = httpx.AsyncClient(transport=transport, timeout=None,
                               limits=httpx.Limits(max_connections=1000, max_keepalive_connections=200))
    escalator = None
    if config.escalation:
        from gateway.escalation import Escalator
        escalator = Escalator(config.escalation, metrics, anthropic_client)
    log_file = open(config.decision_log, "a", encoding="utf-8") if config.decision_log else None

    @asynccontextmanager
    async def lifespan(_):
        yield
        await client.aclose()
        if log_file:
            log_file.close()

    app = FastAPI(title="LLM inference gateway", lifespan=lifespan)
    app.state.router, app.state.metrics, app.state.escalator = router, metrics, escalator

    def write_log(ctx: RequestLog) -> None:
        if log_file:
            log_file.write(json.dumps(asdict(ctx)) + "\n")
            log_file.flush()

    def record(s: BackendState, ctx: RequestLog, ok: bool, started: float, usage: dict | None) -> None:
        name = s.spec.name
        router.release(s, ok)
        metrics.inflight.labels(name).set(s.inflight)
        metrics.requests.labels(ctx.model, name, "ok" if ok else "error").inc()
        metrics.duration.labels(name).observe(time.perf_counter() - started)
        if usage:
            p, c = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
            cost = (p * s.spec.cost.input_per_1m + c * s.spec.cost.output_per_1m) / 1e6
            metrics.tokens.labels(name, "prompt").inc(p)
            metrics.tokens.labels(name, "cached").inc(cached)
            metrics.tokens.labels(name, "completion").inc(c)
            metrics.cost.labels(name).inc(cost)
            ctx.prompt_tokens, ctx.cached_tokens, ctx.completion_tokens, ctx.cost_usd = p, cached, c, cost
        if ok:
            ctx.backend = name

    def start(s: BackendState, ctx: RequestLog) -> float:
        router.acquire(s)
        ctx.attempts.append(s.spec.name)
        metrics.inflight.labels(s.spec.name).set(s.inflight)
        return time.perf_counter()

    def route_headers(d: Decision, s: BackendState) -> dict:
        return {"x-gateway-model": d.model, "x-gateway-backend": s.spec.name, "x-gateway-route-reason": d.reason}

    async def try_unary(s: BackendState, body: dict, d: Decision, ctx: RequestLog):
        """(response, parsed body) on a final answer, (None, None) to try the next candidate."""
        started = start(s, ctx)
        try:
            r = await client.post(f"{s.spec.url}/chat/completions", json={**body, "model": s.spec.model},
                                  timeout=s.spec.timeout_s)
        except httpx.HTTPError:
            record(s, ctx, False, started, None)
            return None, None
        if r.status_code >= 500 or r.status_code == 429:
            record(s, ctx, r.status_code == 429, started, None)  # overload is not a health failure
            return None, None
        if r.status_code >= 400:  # the request itself is bad: retrying elsewhere would not help
            record(s, ctx, True, started, None)
            ctx.status = f"http_{r.status_code}"
            return Response(r.content, r.status_code, media_type="application/json"), None
        data = r.json()
        record(s, ctx, True, started, data.get("usage"))
        ctx.status = "ok"
        ctx.ttft_s = ctx.e2e_s = time.perf_counter() - started
        return JSONResponse({**data, "model": d.model}, headers=route_headers(d, s)), data

    async def try_stream(s: BackendState, body: dict, d: Decision, ctx: RequestLog) -> Response | None:
        client_wants_usage = bool((body.get("stream_options") or {}).get("include_usage"))
        payload = {**body, "model": s.spec.model, "stream_options": {"include_usage": True}}
        started = start(s, ctx)
        timeout = httpx.Timeout(s.spec.timeout_s, read=s.spec.first_token_timeout_s)
        try:
            resp = await client.send(client.build_request("POST", f"{s.spec.url}/chat/completions",
                                                          json=payload, timeout=timeout), stream=True)
        except httpx.HTTPError:
            record(s, ctx, False, started, None)
            return None
        if resp.status_code != 200:
            content = await resp.aread()
            await resp.aclose()
            retry = resp.status_code >= 500 or resp.status_code == 429
            record(s, ctx, not (resp.status_code >= 500), started, None)
            if retry:
                return None
            ctx.status = f"http_{resp.status_code}"
            write_log(ctx)
            return Response(content, resp.status_code, media_type="application/json")

        reader = SSEReader(resp)
        try:
            first = await reader.next_batch()
        except httpx.HTTPError:
            first = None
        if first is None:
            await resp.aclose()
            record(s, ctx, False, started, None)
            return None
        ctx.ttft_s = time.perf_counter() - started
        metrics.ttft.labels(s.spec.name).observe(ctx.ttft_s)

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
                record(s, ctx, ok, started, usage)
                ctx.status = "ok" if ok else "stream_error"
                ctx.e2e_s = time.perf_counter() - started
                write_log(ctx)

        return StreamingResponse(relay(), media_type="text/event-stream", headers=route_headers(d, s))

    def apply_escalation(ctx: RequestLog, out) -> None:
        ctx.escalation = f"{out.trigger}:{out.status}"
        if out.status in ("ok", "refusal"):
            # added, not replaced: an E3 request also consumed tokens on the local attempt it rejected
            u = out.usage
            ctx.backend = config.escalation.public_name
            ctx.prompt_tokens += u.get("prompt_tokens", 0)
            ctx.completion_tokens += u.get("completion_tokens", 0)
            ctx.cached_tokens += (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            ctx.cost_usd += out.cost_usd
            ctx.ttft_s, ctx.e2e_s = out.ttft, out.e2e
            ctx.status = out.status

    async def escalate(trigger: str, body: dict, ctx: RequestLog, headers: dict) -> Response | None:
        if not (escalator and escalator.wants(trigger, headers)):
            return None
        hdr = {"x-gateway-model": config.escalation.public_name, "x-gateway-backend": config.escalation.public_name,
               "x-gateway-route-reason": ctx.route_reason or "", "x-gateway-escalated": trigger}
        if body.get("stream"):
            def done(out):
                apply_escalation(ctx, out)
                write_log(ctx)
            resp, out = await escalator.stream(body, trigger, hdr, done)
            if resp is None:
                ctx.escalation = f"{trigger}:{out.status}"
            return resp
        data, out = await escalator.unary(body, trigger)
        apply_escalation(ctx, out)
        if data is None:
            return None
        write_log(ctx)
        return JSONResponse(data, headers=hdr)

    async def count_tokens(messages: list[dict]) -> int | None:
        if not config.routing.tokenizer_url:
            return None
        payload = {"messages": messages}
        if config.routing.tokenizer_model:
            payload["model"] = config.routing.tokenizer_model
        try:
            r = await client.post(f"{config.routing.tokenizer_url.rstrip('/')}/tokenize", json=payload, timeout=2)
            return r.json()["count"] if r.status_code == 200 else None
        except (httpx.HTTPError, ValueError, KeyError):
            return None  # fall back to the character estimate

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        try:
            body = await request.json()
        except ValueError:
            return _error(400, "body must be JSON", "invalid_request_error")
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            return _error(400, "messages must be a non-empty list", "invalid_request_error")
        headers = dict(request.headers)
        ctx = RequestLog(uuid.uuid4().hex, headers.get("x-request-class", "default"),
                         body.get("model", config.auto_model), bool(body.get("stream")))
        try:
            d = router.decide(ctx.requested_model, messages, headers, await count_tokens(messages))
        except KeyError as e:
            return _error(404, f"unknown model {e.args[0]!r}", "model_not_found")
        ctx.model, ctx.route_reason = d.model, d.reason
        metrics.routes.labels(d.model, d.reason).inc()

        # E1: the client asked for the strongest model (and policy allows it)
        if (resp := await escalate("E1", body, ctx, headers)) is not None:
            return resp

        if not d.candidates:
            # Distinguish "all busy" (client should back off and retry) from "all down".
            busy = any(s.inflight >= s.spec.max_inflight for s in router.states.values()
                       if s.spec.name in config.models[d.model])
            if not busy and (resp := await escalate("E2", body, ctx, headers)) is not None:
                return resp
            metrics.rejected.labels("saturated" if busy else "unavailable").inc()
            ctx.status = "429" if busy else "503"
            write_log(ctx)
            return (_error(429, "all replicas are at capacity", "rate_limit_error", {"Retry-After": "1"}) if busy
                    else _error(503, "no healthy backend", "service_unavailable"))

        previous = None
        for s in d.candidates:
            if not s.available(time.monotonic()):
                continue
            if previous:
                metrics.fallbacks.labels(previous, s.spec.name).inc()
            previous = s.spec.name
            if body.get("stream"):
                if (result := await try_stream(s, body, d, ctx)) is not None:
                    return result
                continue
            result, data = await try_unary(s, body, d, ctx)
            if result is None:
                continue
            # E3: a JSON answer was requested and the local model did not produce valid JSON
            wants_json = (body.get("response_format") or {}).get("type") in ("json_object", "json_schema")
            if data and wants_json and not _valid_json(data["choices"][0]["message"].get("content")):
                if (resp := await escalate("E3", body, ctx, headers)) is not None:
                    return resp
                result.headers["x-gateway-validation"] = "failed"
            write_log(ctx)
            return result

        # E2: every local candidate failed
        if (resp := await escalate("E2", body, ctx, headers)) is not None:
            return resp
        metrics.rejected.labels("all_failed").inc()
        ctx.status = "502"
        write_log(ctx)
        return _error(502, "every candidate backend failed", "backend_error")

    def admin_ok(request: Request) -> bool:
        key = os.getenv("GATEWAY_ADMIN_KEY")
        return bool(key) and request.headers.get("x-admin-key") == key

    @app.get("/admin/escalation")
    def escalation_status():
        if not escalator:
            return {"configured": False}
        return {"configured": True, "enabled": escalator.enabled, "model": config.escalation.model,
                "budget": escalator.budget.status()}

    @app.post("/admin/escalation")
    async def escalation_switch(request: Request):
        if not admin_ok(request):
            return _error(403, "admin key required (GATEWAY_ADMIN_KEY)", "permission_error")
        if not escalator:
            return _error(404, "escalation is not configured", "not_found")
        escalator.enabled = bool((await request.json()).get("enabled"))
        return {"enabled": escalator.enabled}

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
