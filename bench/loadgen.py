"""Streaming load generator for any OpenAI-compatible endpoint (the gateway, vLLM, Ollama...).

Measures per request: TTFT, time per output token (TPOT = decode time / (tokens - 1)) and
end-to-end latency; per run: output tokens/s, requests/s and errors, at each concurrency.
Token counts come from the server's usage report (stream_options.include_usage).

  python -m bench.loadgen --url http://127.0.0.1:8080/v1 --model small --concurrency 1 4 16 \
      --requests 48 --max-tokens 64 --workload short --out results/run.json
"""

import argparse
import asyncio
import json
import os
import statistics
import time
from pathlib import Path

import httpx

from bench.prompts import WORKLOADS


def pct(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    k = (len(s) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


async def one(client: httpx.AsyncClient, args, messages: list[dict]) -> dict:
    body = {"model": args.model, "messages": messages, "max_tokens": args.max_tokens, "temperature": 0,
            "stream": True, "stream_options": {"include_usage": True}}
    if args.ignore_eos:
        body["ignore_eos"] = True  # vLLM extension: always generate max_tokens, for comparable runs
    start = time.perf_counter()
    first, usage, backend = None, None, None
    try:
        async with client.stream("POST", "/chat/completions", json=body) as r:
            if r.status_code != 200:
                return {"ok": False, "status": r.status_code}
            backend = r.headers.get("x-gateway-backend")
            async for line in r.aiter_lines():
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                chunk = json.loads(line[5:])
                if "error" in chunk:
                    return {"ok": False, "status": "stream_error"}
                if chunk.get("usage"):
                    usage = chunk["usage"]
                if first is None and any(c.get("delta", {}).get("content") for c in chunk.get("choices", [])):
                    first = time.perf_counter()
    except httpx.HTTPError as e:
        return {"ok": False, "status": type(e).__name__}
    end = time.perf_counter()
    tokens = (usage or {}).get("completion_tokens", 0)
    ttft = (first or end) - start
    return {"ok": True, "ttft": ttft, "e2e": end - start, "tokens": tokens,
            "prompt_tokens": (usage or {}).get("prompt_tokens", 0), "backend": backend,
            "tpot": (end - (first or end)) / (tokens - 1) if tokens > 1 else None}


async def run_level(args, concurrency: int, prompts: list[list[dict]]) -> dict:
    sem = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(base_url=args.url, timeout=args.timeout, headers=dict(args.header or [])) as client:
        for p in prompts[:2]:  # warm-up, not measured
            await one(client, args, p)

        async def bounded(p):
            async with sem:
                return await one(client, args, p)
        start = time.perf_counter()
        results = await asyncio.gather(*[bounded(prompts[i % len(prompts)]) for i in range(args.requests)])
        wall = time.perf_counter() - start
    ok = [r for r in results if r["ok"]]
    out_tokens = sum(r["tokens"] for r in ok)
    row = {
        "concurrency": concurrency, "requests": len(results), "errors": len(results) - len(ok),
        "wall_s": round(wall, 2), "req_per_s": round(len(ok) / wall, 3),
        "output_tok_per_s": round(out_tokens / wall, 1),
        "ttft_p50_ms": round(pct([r["ttft"] for r in ok], .5) * 1000, 1),
        "ttft_p95_ms": round(pct([r["ttft"] for r in ok], .95) * 1000, 1),
        "tpot_p50_ms": round(pct([r["tpot"] for r in ok if r["tpot"]], .5) * 1000, 2),
        "e2e_p50_s": round(pct([r["e2e"] for r in ok], .5), 3),
        "e2e_p95_s": round(pct([r["e2e"] for r in ok], .95), 3),
        "mean_prompt_tokens": round(statistics.mean([r["prompt_tokens"] for r in ok]), 1) if ok else 0,
        "mean_output_tokens": round(out_tokens / len(ok), 1) if ok else 0,
        "backends": {b: sum(r["backend"] == b for r in ok) for b in {r["backend"] for r in ok} if b},
    }
    if args.usd_per_hour and out_tokens:
        row["usd_per_1m_output_tokens"] = round(args.usd_per_hour / (out_tokens / wall * 3600) * 1e6, 3)
    return row


def to_markdown(title: str, rows: list[dict]) -> str:
    cols = ["concurrency", "req_per_s", "output_tok_per_s", "ttft_p50_ms", "ttft_p95_ms", "tpot_p50_ms",
            "e2e_p95_s", "errors"] + (["usd_per_1m_output_tokens"] if "usd_per_1m_output_tokens" in rows[0] else [])
    lines = [f"### {title}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in rows]
    return "\n".join(lines) + "\n"


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True, help="base URL including /v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 16])
    ap.add_argument("--requests", type=int, default=48)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--workload", choices=sorted(WORKLOADS), default="short")
    ap.add_argument("--ignore-eos", action="store_true")
    ap.add_argument("--usd-per-hour", type=float, default=0.0, help="hardware price, for cost per 1M tokens")
    ap.add_argument("--header", nargs=2, action="append", metavar=("NAME", "VALUE"))
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--title", default="")
    ap.add_argument("--out")
    args = ap.parse_args()

    prompts = WORKLOADS[args.workload]()
    rows = []
    for c in args.concurrency:
        rows.append(await run_level(args, c, prompts))
        print(json.dumps(rows[-1]), flush=True)
    title = args.title or f"{args.model} / {args.workload}"
    md = to_markdown(title, rows)
    print(md)
    if summary := os.getenv("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as f:
            f.write(md + "\n")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"title": title, "args": {k: v for k, v in vars(args).items()
                                                                       if k != "header"}, "rows": rows}, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
