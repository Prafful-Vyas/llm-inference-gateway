#!/usr/bin/env bash
# Gateway overhead: the same mock backend (50 ms TTFT, 20 ms/token) hit directly and through the gateway.
set -euo pipefail
PY=${PY:-python}
# 20 ms/token: asyncio on Windows treats sleeps under its 15.6 ms clock resolution as already due
export MOCK_TTFT_MS=50 MOCK_TPOT_MS=${MOCK_TPOT_MS:-20}
$PY -m uvicorn gateway.mock_llm:app --port 9001 --log-level warning & MOCK=$!
GATEWAY_CONFIG=configs/mock.yaml $PY -m uvicorn gateway.app:create_app_from_env --factory --port 8080 --log-level warning & GW=$!
trap 'kill $MOCK $GW 2>/dev/null || true' EXIT
for _ in $(seq 1 60); do curl -sf localhost:8080/health >/dev/null && curl -sf localhost:9001/docs >/dev/null && break; sleep 0.5; done
ARGS="--concurrency 1 16 64 --requests 128 --max-tokens 32"
$PY -m bench.loadgen --url http://127.0.0.1:9001/v1 --model mock $ARGS --title "Mock backend, direct" --out results/overhead-direct.json
$PY -m bench.loadgen --url http://127.0.0.1:8080/v1 --model small $ARGS --title "Mock backend, through the gateway" --out results/overhead-gateway.json
