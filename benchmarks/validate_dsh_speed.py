# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Copyright (c) 2026 Edward Ashdown
"""Validate true client-perceived decode tok/s vs server-reported tok/s against an OpenAI-compatible router.

Measures TTFT = (first_token - request_start) and end-to-end decode tok/s =
completion_tokens / (t_end - first_token) across a fixed 6-prompt code + prose panel
plus a realistic multi-line Python code-edit refactor prompt.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time
import urllib.request

SHORT_PANEL = [
    ("code", "Write a self-contained Python 3 class implementing a thread-safe LRU cache with TTL expiration, O(1) get/put using an intrusive doubly-linked list, and 5 unit tests using unittest. Include type annotations."),
    ("code", "Implement a complete Rust module for a lock-free ring buffer (SPSC) using std::sync::atomic with Acquire/Release memory ordering, proper cache-line padding, and comprehensive doc comments and tests."),
    ("code", "Write a fast C++20 header-only JSON tokenizer and recursive-descent parser supporting objects, arrays, strings with escapes, numbers, booleans, and null, with line/column error reporting."),
    ("prose", "Explain in detailed technical prose how modern out-of-order superscalar CPUs use Tomasulo's algorithm, reorder buffers, register renaming, and store-to-load forwarding to sustain high IPC while preserving precise exceptions."),
    ("prose", "Describe the physics and engineering challenges of thermal management in high-power external GPU enclosures connected over USB4/PCIe tunneling, covering vapor chambers, heat pipes, fin density, and acoustic trade-offs."),
    ("prose", "Analyze the architectural differences between standard dense Transformers, sparse Mixture-of-Experts models, and looped recurrent-depth Transformers, focusing on memory bandwidth bottlenecks, KV cache scaling, and kernel launch overhead."),
]


def verify_output_sanity(text: str) -> bool:
    if len(text.strip()) < 40:
        return False
    words = text.split()
    if len(words) >= 40:
        shingles = [" ".join(words[i:i + 6]) for i in range(len(words) - 6)]
        if len(set(shingles)) < len(shingles) * 0.45:
            return False
    return True


def dsh_stream_call(
    router_url: str,
    model: str,
    messages: list[dict],
    *,
    temperature: float = 0.6,
    max_tokens: int = 256,
    reasoning_none: bool = True,
) -> dict:
    payload: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if reasoning_none:
        payload["chat_template_kwargs"] = {"reasoning_effort": "none"}

    req = urllib.request.Request(
        router_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t_start = time.perf_counter()
    t_first = None
    chunks, usage, timings = [], {}, {}
    n_sse_events = 0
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
            n_sse_events += 1
            if ev.get("usage"):
                usage = ev["usage"]
            if ev.get("timings"):
                timings = ev["timings"]
            choices = ev.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if piece:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks.append(piece)
    t_end = time.perf_counter()
    comp = int(usage.get("completion_tokens") or timings.get("predicted_n") or 0)
    ttft_ms = round(((t_first or t_end) - t_start) * 1000.0, 1)
    decode_ms = max(1e-3, (t_end - (t_first or t_start)) * 1000.0)
    dsh_tps = round(comp / (decode_ms / 1000.0), 2) if comp > 0 else 0.0
    srv_tps = round(float(timings.get("predicted_per_second") or usage.get("response_token/s") or 0.0), 2)
    dn, da = int(timings.get("draft_n") or 0), int(timings.get("draft_n_accepted") or 0)
    mtp = usage.get("mtp_tokens_per_step")
    return {
        "dsh_tps": dsh_tps,
        "srv_tps": srv_tps,
        "ratio": round(dsh_tps / srv_tps, 3) if srv_tps > 0 else 0.0,
        "ttft_ms": ttft_ms,
        "tokens": comp,
        "sse_events": n_sse_events,
        "accept": round(da / dn, 3) if dn > 0 else (round(float(mtp), 2) if mtp is not None else None),
        "ok": verify_output_sanity("".join(chunks)) and comp >= 60,
    }


def bench_model(router_url: str, model: str, temp: float = 0.6) -> dict:
    print(f"\n=== End-to-End Validation: {model} (temp={temp}) ===", flush=True)
    t0 = time.perf_counter()
    _ = dsh_stream_call(router_url, model, [{"role": "user", "content": "Reply with OK."}], temperature=temp, max_tokens=16)
    print(f"Ready/switched in {time.perf_counter()-t0:.1f}s", flush=True)

    dsh_all, srv_all, code_dsh, prose_dsh = [], [], [], []
    ok_all = True
    for idx, (kind, prompt) in enumerate(SHORT_PANEL):
        r = dsh_stream_call(router_url, model, [{"role": "user", "content": f"[DSH-{idx}] {prompt}"}], temperature=temp, max_tokens=256)
        dsh_all.append(r["dsh_tps"])
        srv_all.append(r["srv_tps"])
        (code_dsh if kind == "code" else prose_dsh).append(r["dsh_tps"])
        ok_all = ok_all and r["ok"]
        print(
            f"  [{idx+1}/6 {kind:5s}] Client={r['dsh_tps']:6.2f} tok/s | Server={r['srv_tps']:6.2f} tok/s "
            f"(parity={r['ratio']*100:5.1f}%) | ttft={r['ttft_ms']:6.1f}ms | sse={r['sse_events']:3d} | acc={r['accept']} | ok={r['ok']}",
            flush=True,
        )

    src_snippet = """def process_batch(items, limit=100, retries=3):
    results = []
    for item in items[:limit]:
        for attempt in range(retries):
            try:
                results.append(transform(item))
                break
            except TimeoutError:
                if attempt == retries - 1:
                    raise
    return results
"""
    r_edit = dsh_stream_call(
        router_url,
        model,
        [{"role": "user", "content": f"Refactor this function to add type annotations and a docstring, keeping the exact logic:\n```python\n{src_snippet}```"}],
        temperature=temp,
        max_tokens=256,
    )
    print(
        f"  [code-edit ] Client={r_edit['dsh_tps']:6.2f} tok/s | Server={r_edit['srv_tps']:6.2f} tok/s "
        f"(parity={r_edit['ratio']*100:5.1f}%) | ttft={r_edit['ttft_ms']:6.1f}ms | acc={r_edit['accept']}",
        flush=True,
    )
    summary = {
        "model": model,
        "temp": temp,
        "client_median_tps": round(statistics.median(dsh_all), 2),
        "srv_median_tps": round(statistics.median(srv_all), 2),
        "parity_pct": round(100.0 * statistics.median(dsh_all) / max(1e-6, statistics.median(srv_all)), 1),
        "code_median_tps": round(statistics.median(code_dsh), 2),
        "prose_median_tps": round(statistics.median(prose_dsh), 2),
        "peak_tps": round(max(dsh_all + [r_edit["dsh_tps"]]), 2),
        "code_edit_tps": r_edit["dsh_tps"],
        "ok": ok_all,
    }
    print(f"--> SUMMARY {model}: {json.dumps(summary)}", flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=os.environ.get("INKLING_ROUTER_URL", "http://127.0.0.1:18173"))
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--models", nargs="*", default=["inkling-2-mini-uncensored", "inkling-2-mini-q8-compact"])
    args = ap.parse_args()
    out = [bench_model(args.url, m, temp=args.temp) for m in args.models]
    print(json.dumps(out, indent=2))
