"""Optional, capped, switchable escalation from self-hosted models to a commercial API (Anthropic).

Triggers: E1 quality header, E2 every local backend failed, E3 local answer failed JSON validation.
Before any call the worst-case cost is reserved against the caps (fail closed); afterwards the
reservation is settled with the real usage. A kill switch works at startup (ESCALATION_ENABLED)
and at runtime (POST /admin/escalation)."""

import os
import time
import uuid
from dataclasses import dataclass, field

from fastapi.responses import StreamingResponse

from gateway.anthropic_adapter import chunk, message_text, to_anthropic, to_openai, usage_of
from gateway.budget import Budget, Caps
from gateway.config import Escalation
from gateway.router import estimate_prompt_tokens


@dataclass
class Outcome:
    trigger: str
    status: str = "pending"            # ok | disabled | trigger_off | too_long | <cap reason> | refusal | error:<type>
    cost_usd: float = 0.0
    usage: dict = field(default_factory=dict)
    ttft: float | None = None
    e2e: float | None = None


class Escalator:
    def __init__(self, cfg: Escalation, metrics, client=None):
        self.cfg, self.metrics = cfg, metrics
        env = os.getenv("ESCALATION_ENABLED")
        self.enabled = cfg.enabled and (env is None or env.lower() not in ("0", "false", "no", "off"))
        c = cfg.caps
        self.budget = Budget(cfg.budget_db, Caps(c.daily_usd, c.total_usd, c.daily_requests))
        self._client = client
        metrics.escalation_budget.labels("day").set(c.daily_usd)
        metrics.escalation_budget.labels("total").set(c.total_usd)
        self._publish_spend()

    @property
    def client(self):
        if self._client is None:
            import anthropic  # imported lazily: the gateway runs without the SDK when escalation is off
            self._client = anthropic.AsyncAnthropic(timeout=self.cfg.timeout_s, max_retries=1)
        return self._client

    def _publish_spend(self):
        st = self.budget.status()
        self.metrics.escalation_spent.labels("day").set(st["day_usd"])
        self.metrics.escalation_spent.labels("total").set(st["total_usd"])

    def wants(self, trigger: str, headers: dict) -> bool:
        t = self.cfg.triggers
        if trigger == "E1":
            if not t.quality_header:
                return False
            name, _, value = t.quality_header.partition("=")
            return headers.get(name.lower(), "").lower() == value.lower()
        return bool({"E2": t.local_failure, "E3": t.validation}.get(trigger))

    def _cost(self, u: dict) -> float:
        p = self.cfg.price
        return (u.get("_fresh", 0) * p.input_per_1m + u["prompt_tokens_details"]["cached_tokens"] * p.cache_read_per_1m
                + u.get("_cache_write", 0) * p.cache_write_per_1m + u["completion_tokens"] * p.output_per_1m) / 1e6

    def _admit(self, body: dict, out: Outcome) -> tuple[int | None, dict | None]:
        if not self.enabled:
            out.status = "disabled"
            return None, None
        est_in = estimate_prompt_tokens(body["messages"])
        if est_in > self.cfg.caps.max_input_tokens:
            out.status = "too_long"
            return None, None
        max_tokens = min(int(body.get("max_tokens") or self.cfg.caps.max_tokens), self.cfg.caps.max_tokens)
        p = self.cfg.price
        worst = (est_in * max(p.input_per_1m, p.cache_write_per_1m) + max_tokens * p.output_per_1m) / 1e6
        rid, reason = self.budget.reserve(worst, out.trigger)
        if rid is None:
            out.status = reason
            self.metrics.rejected.labels("escalation_cap").inc()
            return None, None
        return rid, to_anthropic(body, model=self.cfg.model, max_tokens=max_tokens, effort=self.cfg.effort,
                                 refusal_fallback=self.cfg.refusal_fallback)

    def _done(self, rid: int, out: Outcome, message=None) -> None:
        if message is not None:
            out.usage = usage_of(message)
            out.cost_usd = self._cost(out.usage)
            self.budget.settle(rid, out.cost_usd, out.usage["prompt_tokens"],
                               out.usage["prompt_tokens_details"]["cached_tokens"], out.usage["completion_tokens"])
        else:
            self.budget.release(rid)
        self.metrics.escalations.labels(out.trigger, out.status).inc()
        if out.cost_usd:
            self.metrics.cost.labels(self.cfg.public_name).inc(out.cost_usd)
            self.metrics.tokens.labels(self.cfg.public_name, "prompt").inc(out.usage["prompt_tokens"])
            self.metrics.tokens.labels(self.cfg.public_name, "cached").inc(out.usage["prompt_tokens_details"]["cached_tokens"])
            self.metrics.tokens.labels(self.cfg.public_name, "completion").inc(out.usage["completion_tokens"])
        self._publish_spend()

    async def unary(self, body: dict, trigger: str) -> tuple[dict | None, Outcome]:
        out = Outcome(trigger)
        rid, kwargs = self._admit(body, out)
        if rid is None:
            self.metrics.escalations.labels(trigger, out.status).inc()
            return None, out
        started = time.perf_counter()
        try:
            message = await self.client.beta.messages.create(**kwargs)
        except Exception as e:  # anthropic.APIStatusError / APIConnectionError / timeouts
            out.status = f"error:{type(e).__name__}"
            self._done(rid, out)
            return None, out
        out.e2e = out.ttft = time.perf_counter() - started
        out.status = "refusal" if message.stop_reason == "refusal" else "ok"
        self._done(rid, out, message)
        return (to_openai(message, self.cfg.public_name) if out.status == "ok" else None), out

    async def stream(self, body: dict, trigger: str, headers: dict, on_done) -> tuple[StreamingResponse | None, Outcome]:
        """Opens the stream and waits for the first text before committing (so a failure can still fall
        back to the local answer); on_done(outcome) runs when the stream finishes."""
        out = Outcome(trigger)
        rid, kwargs = self._admit(body, out)
        if rid is None:
            self.metrics.escalations.labels(trigger, out.status).inc()
            return None, out
        started = time.perf_counter()
        manager = self.client.beta.messages.stream(**kwargs)
        try:
            stream = await manager.__aenter__()
            texts = stream.text_stream.__aiter__()
            first = await anext(texts)
        except StopAsyncIteration:  # no text at all: usually a refusal
            message = await stream.get_final_message()
            await manager.__aexit__(None, None, None)
            out.status = "refusal" if message.stop_reason == "refusal" else "empty"
            self._done(rid, out, message)
            return None, out
        except Exception as e:
            out.status = f"error:{type(e).__name__}"
            try:
                await manager.__aexit__(None, None, None)
            except Exception:
                pass
            self._done(rid, out)
            return None, out
        out.ttft = time.perf_counter() - started
        cid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        wants_usage = bool((body.get("stream_options") or {}).get("include_usage"))
        public = self.cfg.public_name

        async def relay():
            message = None
            try:
                yield chunk(cid, public, {"role": "assistant", "content": first})
                async for text in texts:
                    yield chunk(cid, public, {"content": text})
                message = await stream.get_final_message()
                out.status = "refusal" if message.stop_reason == "refusal" else "ok"
                yield chunk(cid, public, {}, finish=("content_filter" if out.status == "refusal" else
                                                    {"max_tokens": "length"}.get(message.stop_reason, "stop")))
                if wants_usage:
                    yield chunk(cid, public, usage=usage_of(message))
                yield b"data: [DONE]\n\n"
            except Exception as e:
                out.status = f"error:{type(e).__name__}"
                yield f'data: {{"error": {{"message": "escalation stream failed: {type(e).__name__}", "type": "backend_error"}}}}\n\n'.encode()
            finally:
                try:
                    await manager.__aexit__(None, None, None)
                except Exception:
                    pass
                out.e2e = time.perf_counter() - started
                self._done(rid, out, message)
                on_done(out)

        return StreamingResponse(relay(), media_type="text/event-stream", headers=headers), out


__all__ = ["Escalator", "Outcome", "message_text"]
