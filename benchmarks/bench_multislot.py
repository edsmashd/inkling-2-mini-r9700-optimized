# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Copyright (c) 2026 Edward Ashdown
"""Concurrent multi-agent swarm stress test against live OpenAI router (127.0.0.1:18173)."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import time
import urllib.request

from validate_dsh_speed import verify_output_sanity

SWARM_TASKS = [
    ("agent-arch", "Design a concise 10-bullet fault-tolerant distributed task queue in Python with backoff and dead-letter handling."),
    ("agent-sql", "Write a PostgreSQL schema and 4 indexed queries for multi-tenant event ingestion with partition pruning."),
    ("agent-rust", "Write a compact Rust async worker pool using tokio::sync::Semaphore with graceful shutdown."),
    ("agent-perf", "Explain 8 concrete ways GPU memory bandwidth and KV cache fragmentation affect multi-agent LLM serving."),
    ("agent-sec", "Outline a zero-trust local-only desktop application security checklist covering loopback auth and firewall rules."),
    ("agent-test", "Write a pytest suite outline with 6 deterministic fixtures for testing concurrent SSE streaming proxies."),
    ("agent-net", "Describe how HTTP SSE chunking interacts with client token speed gauges and backoff timers."),
    ("agent-gpu", "Contrast wave32 vs wave64 register pressure and LDS occupancy on AMD RDNA4 gfx1201."),
]


def _call_agent(url: str, model: str, name: str, prompt: str, max_tokens: int = 160) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.6,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"reasoning_effort": "none"},
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = None
    chunks, usage, timings = [], {}, {}
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                ev = json.loads(body)
            except json.JSONDecodeError:
                continue
            if ev.get("usage"):
                usage = ev["usage"]
            if ev.get("timings"):
                timings = ev["timings"]
            ch = ev.get("choices") or []
            if ch:
                piece = (ch[0].get("delta") or {}).get("content") or (ch[0].get("delta") or {}).get("reasoning_content") or ""
                if piece:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks.append(piece)
    wall = max(1e-3, time.perf_counter() - t0)
    comp = int(usage.get("completion_tokens") or timings.get("predicted_n") or 0)
    text = "".join(chunks)
    return {
        "agent": name,
        "ok": verify_output_sanity(text) and comp >= 30,
        "comp_tokens": comp,
        "ttft_ms": round(((t_first or time.perf_counter()) - t0) * 1000.0, 1),
        "wall_s": round(wall, 2),
        "tps": round(comp / wall, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=os.environ.get("INKLING_ROUTER_URL", "http://127.0.0.1:18173"))
    ap.add_argument("--model", default="inkling-2-mini-uncensored")
    ap.add_argument("--agents", type=int, default=8)
    args = ap.parse_args()

    tasks = SWARM_TASKS[: max(1, min(args.agents, len(SWARM_TASKS)))]
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(tasks)) as pool:
        futs = [pool.submit(_call_agent, args.url, args.model, name, prompt) for name, prompt in tasks]
        rows = [f.result() for f in futs]
    wall = max(1e-3, time.perf_counter() - t0)
    tot_tok = sum(r["comp_tokens"] for r in rows)
    ok_cnt = sum(1 for r in rows if r["ok"])
    summary = {
        "agents": len(tasks),
        "passed": f"{ok_cnt}/{len(tasks)}",
        "total_tokens": tot_tok,
        "wall_s": round(wall, 2),
        "aggregate_tps": round(tot_tok / wall, 2),
        "rows": rows,
    }
    print(json.dumps(summary, indent=2))
    if ok_cnt != len(tasks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
