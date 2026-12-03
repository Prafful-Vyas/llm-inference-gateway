# LLM inference gateway

An OpenAI-compatible gateway for self-hosted LLM servers (vLLM, SGLang, TensorRT-LLM's `trtllm-serve`, Ollama). It provides multi-model routing, replica load balancing, failover, admission control and Prometheus metrics. The repo also includes a streaming load generator that measures TTFT, time per output token, throughput and cost.

In CI, the gateway runs in front of a **real vLLM server** (CPU build, Qwen2.5-0.5B-Instruct) on the GitHub runner. All numbers below come from those runs or from a local GTX 1650.

```
client (OpenAI SDK, curl)
   │  POST /v1/chat/completions   model = "auto" | "small" | "large"
   ▼
gateway (FastAPI) ── route ── pick replica ── stream back ──► /metrics (Prometheus)
   │   rules: header, prompt length, keywords      least in-flight, under max_inflight
   │   failover before first token                 circuit breaker per backend
   ├──► vLLM     (small: Qwen2.5-0.5B)    replicas…
   └──► Ollama / SGLang / mock (large)
```

## What the gateway does

| Concern | Implementation |
|---|---|
| **Multi-model routing** | Clients ask for `auto` or a named model. `auto` applies ordered rules: a quality header, estimated prompt length, or keywords. Each response reports the decision in `x-gateway-model`, `x-gateway-backend` and `x-gateway-route-reason`. |
| **Load balancing** | Picks the replica with the fewest requests in flight, skipping replicas that are at `max_inflight`. |
| **Failover** | Connection errors, 5xx/429 responses and **first-token timeouts** move the request to the next replica, then to the fallback model. Once tokens have reached the client, a backend error ends the stream with an error event; replaying would duplicate text. Backend 4xx responses are passed through without retry. |
| **Circuit breaker** | A backend is skipped after N consecutive failures. After the cooldown, exactly one probe request is allowed through (half-open). |
| **Admission control** | When every replica of a model is saturated, the gateway returns **429 with `Retry-After`** (load shedding) instead of queueing without limit. If they are down instead, it returns 503. |
| **Observability** | Prometheus metrics: `llmgw_ttft_seconds`, `llmgw_inter_token_seconds`, `llmgw_request_seconds`, `llmgw_tokens_total{kind}`, `llmgw_cost_usd_total`, `llmgw_inflight`, `llmgw_circuit_open`, `llmgw_routes_total{reason}`, `llmgw_fallbacks_total`, `llmgw_rejected_total`. Token counts come from the backend's own usage report (`stream_options.include_usage`). The gateway hides that extra chunk unless the client asked for it. |
| **Streaming hot path** | Server-sent events are relayed as raw bytes, one write per network read. JSON is only parsed for the usage chunk. |

## Results

### vLLM on CPU: continuous batching (CI, GitHub runner: 4 vCPU AMD EPYC 7763, AVX2, vLLM 0.34.0)

Qwen2.5-0.5B-Instruct, bf16, `--enforce-eager`, 3 cores pinned. Load is sent through the gateway with 64 output tokens per request (`ignore_eos`).

| Concurrency | Output tok/s | TTFT p50 | Time/output token p50 | e2e p95 | $ / 1M output tokens* |
|---|---|---|---|---|---|
| 1 | 11.3 | 118 ms | 88 ms | 5.8 s | 4.19 |
| 4 | 42.6 | 289 ms | 91 ms | 6.1 s | 1.11 |
| 16 | 144.3 | 789 ms | 100 ms | 7.2 s | 0.33 |
| 32 | 203.5 | 1,482 ms | 136 ms | 10.2 s | 0.23 |

Batching more sequences raises throughput **18×** while per-token latency only grows from 88 to 136 ms, so cost per token falls by the same factor. The trade-off is TTFT, which rises with queue depth. That is the knob `max_inflight` and admission control exist for.

\* Cost = hardware price ÷ measured throughput, with an *assumed* $0.17/hour for a 4-vCPU on-demand VM. It is not a quote.

### vLLM prefix caching (same run)

The same ~1.4k-token system prompt for every request (typical of RAG templates and agent prompts) versus a different prefix per request:

| Workload | TTFT p50 (concurrency 1) | TTFT p50 (concurrency 4) |
|---|---|---|
| unique prefix | 1,597 ms | 668 ms |
| **shared prefix** | **173 ms** | **565 ms** |

At concurrency 1, reusing the cached prefix cuts **TTFT by 89%**. At concurrency 4 the gap narrows because requests queue behind each other's decoding.

### Gateway overhead

| Setup | TTFT p50 direct → via gateway | Throughput direct → via gateway |
|---|---|---|
| vLLM (CI), concurrency 1 | 115 → 118 ms | 11.3 → 11.3 tok/s |
| vLLM (CI), concurrency 16 | 792 → 789 ms | 147.6 → 144.3 tok/s |
| mock, 10 ms/token (CI), concurrency 16 | 52.1 → 54.0 ms | 1,373 → 1,361 tok/s |
| mock, 10 ms/token (CI), concurrency 64 | 81 → 127 ms | 4,791 → 3,892 tok/s |

On a real model the gateway adds about **2–3 ms**, which is within noise. With a very fast fake backend at 64 concurrent streams, a single gateway process becomes the bottleneck (−19% throughput). In production that means running multiple workers or replicas behind a load balancer.

### Routing on a GPU (local: GTX 1650 4 GB, Ollama)

| Model | Concurrency | Output tok/s | TTFT p50 | e2e p95 |
|---|---|---|---|---|
| qwen2.5 0.5B (`small`) | 1 | 97.2 | 221 ms | 0.67 s |
| qwen2.5-coder 3B (`large`) | 1 | 41.8 | 301 ms | 1.49 s |
| qwen2.5 0.5B | 4 | 132.1 | 1,326 ms | 1.88 s |
| qwen2.5-coder 3B | 4 | 49.5 | 3,190 ms | 4.99 s |

Sending easy prompts to the small model cuts e2e p95 by **55%** and gives 2.3× the throughput, compared with sending everything to the large model. Ollama barely gains from concurrency (97 → 132 tok/s, with TTFT ×6), which contrasts with vLLM's 18× above.

## Run it

```bash
pip install -r requirements-dev.txt && pytest                     # 21 tests
GATEWAY_CONFIG=configs/local-ollama.yaml uvicorn gateway.app:create_app_from_env --factory --port 8080
curl localhost:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"auto","messages":[{"role":"user","content":"hi"}],"stream":true}'
python -m bench.loadgen --url http://127.0.0.1:8080/v1 --model small --concurrency 1 4 16 \
  --workload shared-prefix --max-tokens 64 --usd-per-hour 0.17
```

vLLM (as in CI): `docker run -p 8000:8000 --shm-size=4g -e VLLM_CPU_KVCACHE_SPACE=4 -e VLLM_CPU_OMP_THREADS_BIND=0-2 --entrypoint vllm vllm/vllm-openai-cpu:v0.34.0-x86_64 serve Qwen/Qwen2.5-0.5B-Instruct --dtype bfloat16 --max-model-len 4096 --enforce-eager`.
On a GPU, use `vllm/vllm-openai` and point a backend at it. SGLang and `trtllm-serve` expose the same OpenAI API, so they need only a config entry.

## Escalation to a commercial API, decision log, token-accurate routing

Added for [llm-serving-lab](https://github.com/Prafful-Vyas/llm-serving-lab) (projects 04, 05, 08, 09):

* **Escalation to Claude (optional, off by default).**
  - Uses the official `anthropic` SDK on the beta endpoint, with server-side refusal fallbacks.
  - System prompts are marked for prompt caching. Sampling parameters are dropped, because current models reject them. Cost and latency are controlled with `output_config.effort`.
  - **Triggers:** E1, the client sends `x-quality: max`; E2, every local backend failed; E3, a non-streamed JSON request got invalid JSON from the local model.
  - **Hard caps:** a per-request token limit, an input-length limit, and daily and total USD and request caps. Each request **reserves its worst-case cost inside one SQLite write transaction** before calling the API, so concurrent requests cannot overshoot a cap. When a cap is hit, the request is served locally (fail closed).
  - **Kill switch:** `ESCALATION_ENABLED=false` at startup, or `POST /admin/escalation` at runtime (needs `GATEWAY_ADMIN_KEY`).
* **Decision log** (`decision_log:` path): one JSON line per request with class, route and reason, backends tried, escalation outcome, prompt/cached/completion tokens, cost, TTFT and e2e. On E3 requests the log adds the tokens of the rejected local answer to the escalation's, so it reconciles with the Prometheus counters.
* **Routing:**
  - `tokenizer_url` counts prompt tokens with the engine's own `/tokenize`, falling back to the character estimate.
  - New rule conditions: `regex` and `max_prompt_tokens`.
* **Metrics:** `llmgw_escalations_total{trigger,outcome}`, `llmgw_escalation_spent_usd`, `llmgw_escalation_budget_usd`, plus `llmgw_tokens_total{kind="cached"}`.

## Tests (35)

They run against real HTTP mock backends, so streaming, timeouts and dropped connections behave as they do in production. Covered:

- routing rules; replica and fallback failover (unary and streaming);
- the circuit breaker opening, the single half-open probe and recovery;
- first-token timeout; a mid-stream failure ending in an error event with no replay;
- the 429 admission limit; least-in-flight balancing; usage hiding and inclusion; config validation;
- every escalation trigger and the kill switch (environment and runtime);
- cap enforcement, including **50 concurrent escalations with zero overshoot**;
- refusal and API-error fallback to the local model; the decision log; tokenizer-based routing.

The Anthropic tests use a fake client with the SDK's shape. One test drives the **real SDK** through a mock HTTP transport, to prove the request it serialises (beta header, `fallbacks`, `output_config`, `cache_control`, no `temperature`) and that real response objects parse. Not yet done: a call to the live API. The first one will happen in llm-serving-lab project 08, under its $5 cap.

## Notes and limits

* vLLM was measured on **CPU** in CI. No GPU vLLM run was possible here: this laptop's 4 GB GTX 1650 runs on Windows without WSL. The GPU numbers above use Ollama.
* The first CI attempt failed: vLLM's automatic CPU binding gave it 1 core, and `torch.compile` warm-up took more than 15 minutes on the AVX2-only runner. Pinning 3 cores and running eager fixed startup (ready in 45 s).
* Router state (in-flight counts, circuit breakers) lives in one process. Several gateway workers would each keep their own state.
* The prompt-length estimate for routing is about 4 characters per token. Billing uses the backend's reported usage.
