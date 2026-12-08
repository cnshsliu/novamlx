#!/usr/bin/env python3
"""Decode-speed benchmark against a running NovaMLX (OpenAI API, port 6590).

Streams a chat completion and reports TTFT and decode tok/s, measured from the
first content token to the last (the same quantity oMLX reports as "TG tok/s").
Token counts come from the server's usage block when present, else chunk count.

    NOVA_API_KEY=... Scripts/bench-decode.py --model ID [--runs 3] [--max-tokens 512]
        [--prompt code|prose] [--extra '{"use_mtp": true}']

The key is read from $NOVA_API_KEY, or from the first enabled key in
~/.nova/nova_config.db when the variable is unset. It is never printed.
"""
import argparse
import json
import os
import sqlite3
import statistics
import time
import urllib.request

PROMPTS = {
    "code": "Write a complete Python module implementing an LRU cache class with get, put, "
            "delete and resize methods, full type hints, docstrings, and a pytest test suite.",
    "prose": "Write a long, detailed story about a lighthouse keeper who discovers a message "
             "in a bottle. Describe the setting, the characters and the weather.",
}


def api_key() -> str:
    key = os.environ.get("NOVA_API_KEY")
    if key:
        return key
    db = os.path.expanduser("~/.nova/nova_config.db")
    with sqlite3.connect(db) as conn:
        row = conn.execute("select raw_key from api_keys where is_enabled=1 limit 1").fetchone()
    if not row:
        raise SystemExit("no API key: set NOVA_API_KEY")
    return row[0]


def run_once(base: str, key: str, body: dict) -> dict:
    req = urllib.request.Request(
        f"{base}/v1/chat/completions", data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    t0 = time.perf_counter()
    first = last = None
    chunks = 0
    usage = {}
    with urllib.request.urlopen(req, timeout=900) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                data = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if data.get("usage"):
                usage = data["usage"]
            for choice in data.get("choices", []):
                delta = choice.get("delta", {})
                if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                    now = time.perf_counter()
                    first = first or now
                    last = now
                    chunks += 1
    tokens = usage.get("completion_tokens") or chunks
    decode_s = (last - first) if first and last and last > first else 0.0
    return {
        "tokens": tokens,
        "ttft": (first - t0) if first else float("nan"),
        "decode_tps": (tokens - 1) / decode_s if decode_s else 0.0,
        "spec": usage.get("speculation") or usage.get("nova_speculation"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--base", default="http://localhost:6590")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--prompt", default="code", choices=sorted(PROMPTS))
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--thinking", action="store_true", help="leave thinking on")
    ap.add_argument("--extra", default="{}", help="JSON merged into the request body")
    args = ap.parse_args()

    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": PROMPTS[args.prompt]}],
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if not args.thinking:
        body["enable_thinking"] = False
    body.update(json.loads(args.extra))
    key = api_key()
    results = []
    for i in range(args.runs):
        r = run_once(args.base, key, body)
        results.append(r)
        spec = f" spec={json.dumps(r['spec'])}" if r["spec"] else ""
        print(f"run{i + 1}: {r['tokens']} tok  ttft={r['ttft']:.2f}s  "
              f"decode={r['decode_tps']:.1f} tok/s{spec}", flush=True)
    med = statistics.median(r["decode_tps"] for r in results)
    print(f"MEDIAN decode={med:.1f} tok/s  model={args.model} prompt={args.prompt} "
          f"extra={args.extra}")


if __name__ == "__main__":
    main()
