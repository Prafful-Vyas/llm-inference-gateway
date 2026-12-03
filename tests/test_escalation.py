"""Escalation path, budget caps, kill switch and decision log. The Anthropic client is a fake
with the SDK's shape (beta.messages.create / beta.messages.stream), so CI never calls the paid API."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from gateway.budget import Budget, Caps
from tests.conftest import behaviour

pytestmark = pytest.mark.asyncio
MSG = [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "What is 2 + 2?"}]
PRICE = {"input_per_1m": 4.0, "output_per_1m": 20.0, "cache_read_per_1m": 0.2, "cache_write_per_1m": 5.0}


def message(text="Claude says 4", stop="end_turn", fresh=20, read=0, write=0, out=5):
    return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], stop_reason=stop, model="claude-opus-5-5",
                           usage=SimpleNamespace(input_tokens=fresh, output_tokens=out, cache_read_input_tokens=read,
                                                 cache_creation_input_tokens=write))


class FakeStream:
    def __init__(self, msg, parts):
        self.msg, self.parts = msg, parts

    @property
    def text_stream(self):
        async def gen():
            for p in self.parts:
                await asyncio.sleep(0)
                yield p
        return gen()

    async def get_final_message(self):
        return self.msg


class FakeManager:
    def __init__(self, owner, kwargs):
        self.owner, self.kwargs = owner, kwargs

    async def __aenter__(self):
        self.owner.calls.append(self.kwargs)
        if self.owner.error:
            raise self.owner.error
        return FakeStream(self.owner.msg, self.owner.parts)

    async def __aexit__(self, *exc):
        return False


class FakeAnthropic:
    def __init__(self, msg=None, parts=("Claude ", "says ", "4"), error=None, delay=0.0):
        self.msg, self.parts, self.error, self.delay, self.calls = msg or message(), list(parts), error, delay, []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create, stream=self._stream))

    async def _create(self, **kwargs):
        self.calls.append(kwargs)
        await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        return self.msg

    def _stream(self, **kwargs):
        return FakeManager(self, kwargs)


def esc_cfg(tmp_path, **over):
    cfg = {"enabled": True, "price": PRICE, "budget_db": str(tmp_path / "budget.sqlite"),
           "caps": {"max_tokens": 64, "max_input_tokens": 2000, "daily_usd": 1.0, "total_usd": 5.0, "daily_requests": 100}}
    for k, v in over.items():
        cfg[k] = {**cfg.get(k, {}), **v} if isinstance(v, dict) else v
    return cfg


def chat(client, headers=None, **extra):
    body = {"model": "small", "messages": MSG, "max_tokens": 500, "temperature": 0.7, **extra}
    return client.post("/v1/chat/completions", json=body, headers=headers or {})


def metric(app, name, **labels):
    return app.state.metrics.registry.get_sample_value(name, labels) or 0.0


async def test_e1_quality_header_escalates_with_capped_and_cache_marked_request(make_gateway, mocks, tmp_path):
    fake = FakeAnthropic(msg=message(fresh=20, read=1000, write=0, out=5))
    app, client = make_gateway(anthropic_client=fake, escalation=esc_cfg(tmp_path))
    r = await chat(client, headers={"x-quality": "max"})
    assert r.status_code == 200 and r.headers["x-gateway-escalated"] == "E1"
    assert r.json()["choices"][0]["message"]["content"] == "Claude says 4"
    assert r.json()["usage"]["prompt_tokens_details"]["cached_tokens"] == 1000
    sent = fake.calls[0]
    assert sent["model"] == "claude-opus-5-5" and sent["max_tokens"] == 64  # forced per-request cap
    assert "temperature" not in sent and sent["output_config"] == {"effort": "low"}
    assert sent["system"][0]["cache_control"] == {"type": "ephemeral"} and sent["fallbacks"] == "default"
    assert [m["role"] for m in sent["messages"]] == ["user"]
    assert behaviour(mocks, "small-a").calls + behaviour(mocks, "small-b").calls == 0
    expected = (20 * 4.0 + 1000 * 0.2 + 5 * 20.0) / 1e6
    assert metric(app, "llmgw_cost_usd_total", backend="escalation") == pytest.approx(expected)
    assert app.state.escalator.budget.status()["day_usd"] == pytest.approx(expected)


async def test_kill_switch_env_and_runtime_admin(make_gateway, tmp_path, monkeypatch):
    fake = FakeAnthropic()
    monkeypatch.setenv("ESCALATION_ENABLED", "false")
    app, client = make_gateway(anthropic_client=fake, escalation=esc_cfg(tmp_path))
    r = await chat(client, headers={"x-quality": "max"})
    assert "x-gateway-escalated" not in r.headers and fake.calls == []
    monkeypatch.setenv("GATEWAY_ADMIN_KEY", "k")
    assert (await client.post("/admin/escalation", json={"enabled": True})).status_code == 403
    assert (await client.post("/admin/escalation", json={"enabled": True}, headers={"x-admin-key": "k"})).json() == {"enabled": True}
    assert (await chat(client, headers={"x-quality": "max"})).headers["x-gateway-escalated"] == "E1"
    await client.post("/admin/escalation", json={"enabled": False}, headers={"x-admin-key": "k"})
    assert "x-gateway-escalated" not in (await chat(client, headers={"x-quality": "max"})).headers
    assert len(fake.calls) == 1


@pytest.mark.parametrize("stream", [False, True])
async def test_e2_local_failure_falls_back_to_api(make_gateway, mocks, tmp_path, stream):
    fake = FakeAnthropic()
    app, client = make_gateway(anthropic_client=fake, escalation=esc_cfg(tmp_path),
                               routing={"default": "small", "rules": [], "fallback": {}})
    behaviour(mocks, "small-a").fail_status = behaviour(mocks, "small-b").fail_status = 500
    r = await chat(client, stream=stream)
    assert r.status_code == 200 and r.headers["x-gateway-escalated"] == "E2"
    if stream:
        events = [line[6:] for line in r.text.splitlines() if line.startswith("data: ")]
        assert events[-1] == "[DONE]"
        text = "".join(json.loads(e)["choices"][0]["delta"].get("content", "") for e in events[:-1]
                       if json.loads(e)["choices"])
        assert text == "Claude says 4"
    assert metric(app, "llmgw_escalations_total", trigger="E2", outcome="ok") == 1


async def test_e3_invalid_local_json_escalates_or_is_flagged(make_gateway, mocks, tmp_path):
    fake = FakeAnthropic(msg=message(text='{"answer": 4}'))
    _, client = make_gateway(anthropic_client=fake, escalation=esc_cfg(tmp_path))
    for n in ("small-a", "small-b"):
        behaviour(mocks, n).reply = "the answer is four"  # not JSON
    r = await chat(client, response_format={"type": "json_object"})
    assert r.headers["x-gateway-escalated"] == "E3" and json.loads(r.json()["choices"][0]["message"]["content"])
    assert "only a valid JSON object" in fake.calls[0]["system"][0]["text"]
    _, client = make_gateway(anthropic_client=fake, escalation=esc_cfg(tmp_path, triggers={"validation": False}))
    for n in ("small-a", "small-b"):
        behaviour(mocks, n).reply = "the answer is four"
    r = await chat(client, response_format={"type": "json_object"})
    assert "x-gateway-escalated" not in r.headers and r.headers["x-gateway-validation"] == "failed"


async def test_cap_reached_serves_locally_and_counts_rejection(make_gateway, tmp_path):
    fake = FakeAnthropic()
    app, client = make_gateway(anthropic_client=fake, escalation=esc_cfg(tmp_path, caps={"daily_usd": 0.000001}))
    r = await chat(client, headers={"x-quality": "max"})
    assert r.status_code == 200 and "x-gateway-escalated" not in r.headers and fake.calls == []
    assert metric(app, "llmgw_escalations_total", trigger="E1", outcome="daily_usd_cap") == 1
    assert metric(app, "llmgw_rejected_total", reason="escalation_cap") == 1


async def test_concurrent_escalations_never_overshoot_the_cap(make_gateway, tmp_path):
    # worst case per request: (est_in * 5.0 + 64 * 20.0) / 1e6 ~= 0.0014 USD; cap fits exactly 5
    fake = FakeAnthropic(delay=0.05)
    worst = (len("You are terse.What is 2 + 2?") // 4 + 8) * 5.0 / 1e6 + 64 * 20.0 / 1e6
    app, client = make_gateway(anthropic_client=fake, escalation=esc_cfg(tmp_path, caps={"daily_usd": worst * 5.5}))
    rs = await asyncio.gather(*[chat(client, headers={"x-quality": "max"}) for _ in range(50)])
    escalated = sum("x-gateway-escalated" in r.headers for r in rs)
    assert escalated == 5 and len(fake.calls) == 5
    assert all(r.status_code == 200 for r in rs)  # the rest were served locally
    assert app.state.escalator.budget.status()["day_usd"] <= worst * 5.5


async def test_refusal_and_api_error_fall_back_to_local(make_gateway, tmp_path):
    for fake in (FakeAnthropic(msg=message(text="", stop="refusal")), FakeAnthropic(error=RuntimeError("boom"))):
        app, client = make_gateway(anthropic_client=fake, escalation=esc_cfg(tmp_path))
        r = await chat(client, headers={"x-quality": "max"})
        assert r.status_code == 200 and "x-gateway-escalated" not in r.headers
        assert r.headers["x-gateway-backend"] in ("small-a", "small-b")
    assert metric(app, "llmgw_escalations_total", trigger="E1", outcome="error:RuntimeError") == 1
    st = app.state.escalator.budget.status()
    assert st["day_requests"] == 1  # the refusal was settled (billed usage); the error reservation was released


async def test_too_long_prompts_are_never_escalated(make_gateway, tmp_path):
    fake = FakeAnthropic()
    app, client = make_gateway(anthropic_client=fake, escalation=esc_cfg(tmp_path, caps={"max_input_tokens": 50}))
    r = await client.post("/v1/chat/completions", headers={"x-quality": "max"},
                          json={"model": "small", "max_tokens": 5, "messages": [{"role": "user", "content": "x" * 4000}]})
    assert "x-gateway-escalated" not in r.headers and fake.calls == []
    assert metric(app, "llmgw_escalations_total", trigger="E1", outcome="too_long") == 1


async def test_decision_log_records_route_tokens_and_escalation(make_gateway, tmp_path):
    log = tmp_path / "decisions.jsonl"
    _, client = make_gateway(anthropic_client=FakeAnthropic(), escalation=esc_cfg(tmp_path), decision_log=str(log))
    await client.post("/v1/chat/completions", headers={"x-request-class": "math"},
                      json={"model": "auto", "max_tokens": 5, "messages": [{"role": "user", "content": "Prove it"}]})
    await chat(client, stream=True)
    await chat(client, headers={"x-quality": "max"})
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert [r["request_class"] for r in rows] == ["math", "default", "default"]
    assert rows[0]["model"] == "large" and rows[0]["route_reason"] == "reasoning_keyword" and rows[0]["completion_tokens"] == 5
    assert rows[1]["stream"] and rows[1]["backend"] in ("small-a", "small-b") and rows[1]["ttft_s"] > 0
    assert rows[2]["escalation"] == "E1:ok" and rows[2]["backend"] == "escalation" and rows[2]["cost_usd"] > 0


async def test_routing_uses_engine_tokenizer_and_new_conditions(make_gateway, mocks):
    url = mocks["large"][0].removesuffix("/v1")
    behaviour(mocks, "large").tokenize_scale = 1000  # the engine says the short prompt is long
    _, client = make_gateway(routing={"default": "small", "tokenizer_url": url, "fallback": {}, "rules": [
        {"when": {"regex": r"\bsql\b"}, "model": "large", "reason": "sql"},
        {"when": {"min_prompt_tokens": 500}, "model": "large", "reason": "long_prompt"},
        {"when": {"max_prompt_tokens": 4}, "model": "large", "reason": "tiny"}]})
    r = await client.post("/v1/chat/completions", json={"model": "auto", "max_tokens": 3,
                                                        "messages": [{"role": "user", "content": "hello there friend"}]})
    assert r.headers["x-gateway-route-reason"] == "long_prompt"
    r = await client.post("/v1/chat/completions", json={"model": "auto", "max_tokens": 3,
                                                        "messages": [{"role": "user", "content": "write SQL now"}]})
    assert r.headers["x-gateway-route-reason"] == "sql"


def test_budget_reserve_settle_release(tmp_path):
    b = Budget(str(tmp_path / "b.sqlite"), Caps(daily_usd=1.0, total_usd=1.5, daily_requests=3))
    r1, _ = b.reserve(0.6, "E1")
    assert b.reserve(0.5, "E1") == (None, "daily_usd_cap")  # 0.6 pending + 0.5 > 1.0
    b.settle(r1, 0.1)
    r2, _ = b.reserve(0.5, "E1")
    b.release(r2)
    assert b.status()["day_usd"] == pytest.approx(0.1) and b.status()["day_requests"] == 1
    b.reserve(0.1, "E2")
    b.reserve(0.1, "E2")
    assert b.reserve(0.1, "E2") == (None, "daily_requests_cap")


async def test_e3_decision_log_counts_local_and_escalated_tokens(make_gateway, mocks, tmp_path):
    log = tmp_path / "d.jsonl"
    app, client = make_gateway(anthropic_client=FakeAnthropic(msg=message(text='{"a": 1}', fresh=20, out=5)),
                               escalation=esc_cfg(tmp_path), decision_log=str(log))
    for n in ("small-a", "small-b"):
        behaviour(mocks, n).reply = "not json"
    await chat(client, response_format={"type": "json_object"})
    row = json.loads(log.read_text().splitlines()[0])
    local_completion = 500  # the mock returns max_tokens tokens for the rejected local answer
    assert row["escalation"] == "E3:ok" and row["completion_tokens"] == local_completion + 5
    prom = sum(metric(app, "llmgw_tokens_total", backend=b, kind="completion") for b in ("small-a", "small-b", "escalation"))
    assert prom == row["completion_tokens"]
