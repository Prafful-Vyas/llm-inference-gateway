import asyncio
import json

import pytest

from gateway.config import Config
from tests.conftest import behaviour

pytestmark = pytest.mark.asyncio

MSG = [{"role": "user", "content": "What is 2 + 2?"}]


def chat(client, model="auto", messages=MSG, headers=None, **extra):
    return client.post("/v1/chat/completions", json={"model": model, "messages": messages, "max_tokens": 5, **extra},
                       headers=headers or {})


def sse_events(text: str) -> list:
    return [line[6:] for line in text.splitlines() if line.startswith("data: ")]


def metric(app, name: str, **labels) -> float:
    value = app.state.metrics.registry.get_sample_value(name, labels)
    return value or 0.0


async def test_explicit_model_is_served_and_named_in_response(make_gateway):
    app, client = make_gateway()
    r = await chat(client, model="large")
    assert r.status_code == 200
    assert r.json()["model"] == "large" and r.headers["x-gateway-backend"] == "large"
    assert r.json()["choices"][0]["message"]["content"].startswith("large0")
    assert metric(app, "llmgw_tokens_total", backend="large", kind="completion") == 5
    assert metric(app, "llmgw_cost_usd_total", backend="large") > 0


@pytest.mark.parametrize("messages,headers,model,reason", [
    (MSG, {}, "small", "default"),
    ([{"role": "user", "content": "word " * 600}], {}, "large", "long_prompt"),
    (MSG, {"X-Quality": "high"}, "large", "quality_header"),
    ([{"role": "user", "content": "Prove that sqrt(2) is irrational"}], {}, "large", "reasoning_keyword"),
])
async def test_auto_routing_rules(make_gateway, messages, headers, model, reason):
    _, client = make_gateway()
    r = await chat(client, messages=messages, headers=headers)
    assert (r.headers["x-gateway-model"], r.headers["x-gateway-route-reason"]) == (model, reason)


async def test_bad_requests(make_gateway):
    _, client = make_gateway()
    assert (await chat(client, model="gpt-9")).status_code == 404
    assert (await client.post("/v1/chat/completions", json={"model": "auto", "messages": []})).status_code == 400
    assert (await client.post("/v1/chat/completions", content=b"{nope")).status_code == 400


async def test_backend_4xx_is_passed_through_without_retry(make_gateway, mocks):
    _, client = make_gateway()
    behaviour(mocks, "small-a").fail_status = behaviour(mocks, "small-b").fail_status = 400
    r = await chat(client, model="small")
    assert r.status_code == 400
    assert behaviour(mocks, "large").calls == 0


async def test_streaming_relays_tokens_and_hides_unrequested_usage(make_gateway):
    app, client = make_gateway()
    r = await chat(client, model="small", stream=True)
    events = sse_events(r.text)
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    assert all(c["choices"] for c in chunks)  # no usage-only chunk leaked to the client
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert text.split() == [f"{r.headers['x-gateway-backend']}{i}" for i in range(5)]
    backend = r.headers["x-gateway-backend"]
    assert metric(app, "llmgw_tokens_total", backend=backend, kind="completion") == 5
    assert metric(app, "llmgw_ttft_seconds_count", backend=backend) == 1


async def test_streaming_includes_usage_when_client_asks(make_gateway):
    _, client = make_gateway()
    r = await chat(client, model="small", stream=True, stream_options={"include_usage": True})
    usage = [json.loads(e)["usage"] for e in sse_events(r.text)[:-1] if json.loads(e).get("usage")]
    assert usage == [{"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8}]


async def test_failover_to_replica_then_fallback_model(make_gateway, mocks):
    app, client = make_gateway()
    behaviour(mocks, "small-a").fail_status = 500
    behaviour(mocks, "small-b").fail_status = 503
    for stream in (False, True):
        r = await chat(client, model="small", stream=stream)
        assert r.status_code == 200 and r.headers["x-gateway-backend"] == "large"
    assert metric(app, "llmgw_requests_total", model="small", backend="small-a", status="error") == 2
    assert metric(app, "llmgw_fallbacks_total", from_backend="small-b", to_backend="large") == 2


async def test_circuit_breaker_opens_then_half_open_probe_closes_it(make_gateway, mocks):
    app, client = make_gateway(models={"small": ["small-a"], "large": ["large"]})
    a = behaviour(mocks, "small-a")
    a.fail_status = 500
    for _ in range(3):
        assert (await chat(client, model="small")).headers["x-gateway-backend"] == "large"
    assert a.calls == 3
    await chat(client, model="small")
    assert a.calls == 3  # circuit open: the failing backend is not called
    assert (await client.get("/metrics")).text.count('llmgw_circuit_open{backend="small-a"} 1.0') == 1
    a.fail_status = 0
    await asyncio.sleep(0.6)  # cooldown
    r = await chat(client, model="small")
    assert r.headers["x-gateway-backend"] == "small-a" and a.calls == 4
    assert app.state.router.states["small-a"].failures == 0


async def test_slow_first_token_fails_over(make_gateway, mocks):
    _, client = make_gateway(backend_overrides={"small-a": {"first_token_timeout_s": 0.3},
                                                "small-b": {"first_token_timeout_s": 0.3}})
    behaviour(mocks, "small-a").ttft_ms = behaviour(mocks, "small-b").ttft_ms = 2000
    r = await chat(client, model="small", stream=True)
    assert r.headers["x-gateway-backend"] == "large"
    assert sse_events(r.text)[-1] == "[DONE]"


async def test_mid_stream_failure_ends_with_error_event_not_replay(make_gateway, mocks):
    app, client = make_gateway(models={"small": ["small-a"], "large": ["large"]})
    behaviour(mocks, "small-a").fail_mid_stream_after = 2
    r = await chat(client, model="small", stream=True)
    events = sse_events(r.text)
    assert "error" in json.loads(events[-1])
    assert behaviour(mocks, "large").calls == 0
    assert metric(app, "llmgw_requests_total", model="small", backend="small-a", status="error") == 1


async def test_admission_control_returns_429_when_saturated(make_gateway, mocks):
    _, client = make_gateway(models={"small": ["small-a"], "large": ["large"]},
                             routing={"default": "small", "rules": [], "fallback": {}},
                             backend_overrides={"small-a": {"max_inflight": 1}})
    behaviour(mocks, "small-a").ttft_ms = 400
    slow = asyncio.create_task(chat(client, model="small"))
    await asyncio.sleep(0.1)
    busy = await chat(client, model="small")
    assert busy.status_code == 429 and busy.headers["retry-after"] == "1"
    assert (await slow).status_code == 200


async def test_least_inflight_balances_replicas(make_gateway, mocks):
    _, client = make_gateway()
    behaviour(mocks, "small-a").ttft_ms = behaviour(mocks, "small-b").ttft_ms = 200
    results = await asyncio.gather(*[chat(client, model="small") for _ in range(8)])
    served = [r.headers["x-gateway-backend"] for r in results]
    assert served.count("small-a") == served.count("small-b") == 4


async def test_models_health_and_admin(make_gateway):
    _, client = make_gateway()
    assert [m["id"] for m in (await client.get("/v1/models")).json()["data"]] == ["auto", "small", "large"]
    assert (await client.get("/health")).json()["status"] == "ok"
    assert {b["name"] for b in (await client.get("/admin/backends")).json()} == {"small-a", "small-b", "large"}


def test_config_rejects_unknown_references():
    with pytest.raises(ValueError):
        Config.model_validate({"backends": [], "models": {"m": ["ghost"]}, "routing": {"default": "m"}})
    with pytest.raises(ValueError):
        Config.model_validate({"backends": [{"name": "b", "url": "u", "model": "x"}], "models": {"m": ["b"]},
                               "routing": {"default": "nope"}})
