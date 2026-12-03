"""Gateway configuration (YAML). Backends are OpenAI-compatible servers (vLLM, SGLang,
TensorRT-LLM's trtllm-serve, Ollama); public models map to one or more backend replicas."""

import os
import re
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator


class Cost(BaseModel):
    input_per_1m: float = 0.0   # USD per 1M prompt tokens
    output_per_1m: float = 0.0  # USD per 1M completion tokens


class Backend(BaseModel):
    name: str
    url: str                          # base URL including /v1
    model: str                        # model id the backend serves
    max_inflight: int = Field(32, ge=1)  # admission limit; beyond it the replica is skipped
    timeout_s: float = 120.0
    first_token_timeout_s: float = 30.0  # fail over if no first token in time
    cost: Cost = Cost()


class Condition(BaseModel):
    min_prompt_tokens: int | None = None
    max_prompt_tokens: int | None = None
    header: str | None = None         # e.g. "x-quality=high"
    any_keyword: list[str] | None = None
    regex: str | None = None          # matched case-insensitively against the user/system text


class Rule(BaseModel):
    when: Condition
    model: str
    reason: str


class Routing(BaseModel):
    rules: list[Rule] = []
    default: str
    fallback: dict[str, list[str]] = {}  # public model -> models to try when all its replicas fail
    tokenizer_url: str | None = None     # vLLM server root: count prompt tokens with /tokenize instead of chars/4
    tokenizer_model: str | None = None


class EscalationPrice(BaseModel):
    input_per_1m: float
    output_per_1m: float
    cache_read_per_1m: float = 0.0
    cache_write_per_1m: float = 0.0


class EscalationCaps(BaseModel):
    max_tokens: int = 1024            # per-request output cap (forced)
    max_input_tokens: int = 8000      # longer prompts are never escalated
    daily_usd: float = 1.0
    total_usd: float = 5.0
    daily_requests: int = 500


class EscalationTriggers(BaseModel):
    quality_header: str | None = "x-quality=max"  # E1
    local_failure: bool = True                    # E2: every local candidate failed
    validation: bool = True                       # E3: non-streamed JSON request got invalid JSON locally


class Escalation(BaseModel):
    enabled: bool = False             # ESCALATION_ENABLED=false and POST /admin/escalation also switch it off
    provider: str = "anthropic"
    model: str = "claude-opus-5-5"
    public_name: str = "escalation"
    effort: str | None = "low"
    refusal_fallback: bool = True
    timeout_s: float = 60
    price: EscalationPrice
    caps: EscalationCaps = EscalationCaps()
    triggers: EscalationTriggers = EscalationTriggers()
    budget_db: str = "escalation-budget.sqlite"


class Breaker(BaseModel):
    failures: int = 3       # consecutive failures that open the circuit
    cooldown_s: float = 30  # then one trial request is let through (half-open)


class Config(BaseModel):
    backends: list[Backend]
    models: dict[str, list[str]]  # public model name -> backend names (replicas)
    routing: Routing
    circuit_breaker: Breaker = Breaker()
    auto_model: str = "auto"
    escalation: Escalation | None = None
    decision_log: str | None = None   # JSONL path: one line per request (route, backend, tokens, latency, cost)

    @model_validator(mode="after")
    def check_refs(self):
        names = {b.name for b in self.backends}
        for model, replicas in self.models.items():
            missing = set(replicas) - names
            assert not missing, f"model {model} references unknown backends {missing}"
        targets = [self.routing.default, *(r.model for r in self.routing.rules),
                   *self.routing.fallback, *(m for ms in self.routing.fallback.values() for m in ms)]
        unknown = set(targets) - set(self.models)
        assert not unknown, f"routing references unknown models {unknown}"
        return self


def _expand_env(text: str) -> str:
    """${VAR} or ${VAR:-default} in the YAML, so URLs differ per environment."""
    return re.sub(r"\$\{(\w+)(?::-([^}]*))?\}", lambda m: os.getenv(m.group(1), m.group(2) or ""), text)


def load(path: str | Path) -> Config:
    return Config.model_validate(yaml.safe_load(_expand_env(Path(path).read_text(encoding="utf-8"))))
