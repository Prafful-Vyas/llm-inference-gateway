import socket
import threading
import time

import httpx
import pytest
import uvicorn

from gateway.app import create_app
from gateway.config import Config
from gateway.mock_llm import Behaviour, create_mock

MOCKS = ["small-a", "small-b", "large"]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server(uvicorn.Server):
    def install_signal_handlers(self):  # running in a thread
        pass


@pytest.fixture(scope="session")
def mocks():
    """Real HTTP mock backends (streaming, timeouts and dropped connections behave as in production)."""
    out = {}
    for name in MOCKS:
        port, behaviour = _free_port(), Behaviour()
        server = Server(uvicorn.Config(create_mock(name, behaviour), host="127.0.0.1", port=port, log_level="error"))
        threading.Thread(target=server.run, daemon=True).start()
        out[name] = (f"http://127.0.0.1:{port}/v1", behaviour, server)
    for url, _, server in out.values():
        while not server.started:
            time.sleep(0.02)
    yield out
    for _, _, server in out.values():
        server.should_exit = True


@pytest.fixture
def make_gateway(mocks):
    for _, b, _ in mocks.values():  # reset injected behaviour between tests
        b.__dict__.update(Behaviour().__dict__)

    def build(anthropic_client=None, **overrides):
        cfg = {
            "backends": [{"name": n, "url": mocks[n][0], "model": f"model-{n}",
                          "cost": {"input_per_1m": 1.0, "output_per_1m": 2.0}} for n in MOCKS],
            "models": {"small": ["small-a", "small-b"], "large": ["large"]},
            "routing": {
                "default": "small",
                "rules": [
                    {"when": {"header": "x-quality=high"}, "model": "large", "reason": "quality_header"},
                    {"when": {"min_prompt_tokens": 500}, "model": "large", "reason": "long_prompt"},
                    {"when": {"any_keyword": ["prove", "step by step"]}, "model": "large", "reason": "reasoning_keyword"},
                ],
                "fallback": {"small": ["large"]},
            },
            "circuit_breaker": {"failures": 3, "cooldown_s": 0.5},
        }
        for key, value in overrides.items():
            if key == "backend_overrides":
                for b in cfg["backends"]:
                    b.update(value.get(b["name"], {}))
            else:
                cfg[key] = value
        app = create_app(Config.model_validate(cfg), anthropic_client=anthropic_client)
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw", timeout=30)
        return app, client

    return build


def behaviour(mocks, name) -> Behaviour:
    return mocks[name][1]
