"""Model routing, replica selection and per-backend circuit breakers."""

import re
import time
from dataclasses import dataclass, field

from gateway.config import Backend, Config


def estimate_prompt_tokens(messages: list[dict]) -> int:
    """Cheap estimate (~4 characters per token) used only for routing decisions;
    billing uses the token counts the backend reports."""
    chars = 0
    for m in messages:
        c = m.get("content")
        if isinstance(c, str):
            chars += len(c)
        elif isinstance(c, list):  # content parts
            chars += sum(len(p.get("text", "")) for p in c if isinstance(p, dict))
    return chars // 4 + 4 * len(messages)


@dataclass
class BackendState:
    spec: Backend
    inflight: int = 0
    failures: int = 0
    open_until: float = 0.0
    half_open_trial: bool = False

    def available(self, now: float) -> bool:
        # closed or cooled down, no probe already running, and under the admission limit
        return self.inflight < self.spec.max_inflight and now >= self.open_until and not self.half_open_trial

    @property
    def circuit_open(self) -> bool:
        return self.open_until > time.monotonic()


@dataclass
class Decision:
    model: str
    reason: str
    candidates: list[BackendState] = field(default_factory=list)


class Router:
    def __init__(self, config: Config):
        self.config = config
        self.states = {b.name: BackendState(b) for b in config.backends}

    def pick_model(self, requested: str, messages: list[dict], headers: dict[str, str],
                   prompt_tokens: int | None = None) -> tuple[str, str]:
        if requested != self.config.auto_model:
            if requested not in self.config.models:
                raise KeyError(requested)
            return requested, "explicit"
        tokens = prompt_tokens if prompt_tokens is not None else estimate_prompt_tokens(messages)
        text = " ".join(m.get("content", "") for m in messages if isinstance(m.get("content"), str)).lower()
        for rule in self.config.routing.rules:
            w = rule.when
            if w.min_prompt_tokens is not None and tokens < w.min_prompt_tokens:
                continue
            if w.max_prompt_tokens is not None and tokens > w.max_prompt_tokens:
                continue
            if w.header:
                name, _, value = w.header.partition("=")
                if headers.get(name.lower(), "").lower() != value.lower():
                    continue
            if w.any_keyword and not any(k.lower() in text for k in w.any_keyword):
                continue
            if w.regex and not re.search(w.regex, text, re.I):
                continue
            return rule.model, rule.reason
        return self.config.routing.default, "default"

    def candidates(self, model: str) -> list[BackendState]:
        """Healthy replicas of `model` (least in-flight first), then those of its fallbacks."""
        now = time.monotonic()
        out = []
        for m in [model, *self.config.routing.fallback.get(model, [])]:
            replicas = [self.states[n] for n in self.config.models[m]]
            out += sorted((s for s in replicas if s.available(now) and s not in out), key=lambda s: s.inflight)
        return out

    def decide(self, requested: str, messages: list[dict], headers: dict[str, str],
               prompt_tokens: int | None = None) -> Decision:
        model, reason = self.pick_model(requested, messages, headers, prompt_tokens)
        return Decision(model, reason, self.candidates(model))

    # circuit breaker bookkeeping
    def acquire(self, s: BackendState) -> None:
        s.inflight += 1
        if s.failures >= self.config.circuit_breaker.failures:
            s.half_open_trial = True  # only this request probes a recovering backend

    def release(self, s: BackendState, ok: bool) -> None:
        s.inflight -= 1
        s.half_open_trial = False
        if ok:
            s.failures, s.open_until = 0, 0.0
            return
        s.failures += 1
        if s.failures >= self.config.circuit_breaker.failures:
            s.open_until = time.monotonic() + self.config.circuit_breaker.cooldown_s
