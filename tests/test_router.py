import time

from gateway.config import Config
from gateway.router import Router, estimate_prompt_tokens

CFG = Config.model_validate({
    "backends": [{"name": n, "url": "http://x/v1", "model": n, "max_inflight": 2} for n in ("a", "b", "c")],
    "models": {"small": ["a", "b"], "large": ["c"]},
    "routing": {"default": "small", "fallback": {"small": ["large"]}},
    "circuit_breaker": {"failures": 2, "cooldown_s": 0.2},
})


def names(states):
    return [s.spec.name for s in states]


def test_prompt_token_estimate_handles_string_and_part_content():
    assert estimate_prompt_tokens([{"role": "user", "content": "x" * 400}]) == 104
    assert estimate_prompt_tokens([{"role": "user", "content": [{"type": "text", "text": "x" * 40}]}]) == 14


def test_candidates_prefer_least_loaded_replica_then_fallback():
    r = Router(CFG)
    r.acquire(r.states["a"])
    assert names(r.candidates("small")) == ["b", "a", "c"]


def test_saturated_replica_is_skipped():
    r = Router(CFG)
    for _ in range(2):
        r.acquire(r.states["a"])
    assert names(r.candidates("small")) == ["b", "c"]


def test_breaker_allows_exactly_one_probe_after_cooldown():
    r = Router(CFG)
    a = r.states["a"]
    for _ in range(2):
        r.acquire(a)
        r.release(a, ok=False)
    assert "a" not in names(r.candidates("small"))
    time.sleep(0.25)
    assert "a" in names(r.candidates("small"))
    r.acquire(a)  # the probe
    assert "a" not in names(r.candidates("small"))  # no second request while probing
    r.release(a, ok=False)  # probe failed: open again for another cooldown
    assert "a" not in names(r.candidates("small")) and a.circuit_open
    time.sleep(0.25)
    r.acquire(a)
    r.release(a, ok=True)
    assert a.failures == 0 and not a.circuit_open
