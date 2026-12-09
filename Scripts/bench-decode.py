#!/usr/bin/env python3
"""Decode-speed benchmark against a running NovaMLX (OpenAI API, port 6590).

Streams a chat completion and reports TTFT, decode tok/s (first to last content
chunk) and e2e tok/s (request start to stream end). Use e2e to compare servers:
oMLX buffers its stream, which inflates the first-to-last figure.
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


def other_clients(port: int) -> int:
    """Established connections to `port` from processes other than this one.

    Another client sharing the server (e.g. a crawler) queues behind or
    batches with the benchmark and skews it; runs wait until it is idle.
    """
    import subprocess
    try:
        out = subprocess.run(
            ["lsof", "-nP", f"-iTCP:{port}", "-sTCP:ESTABLISHED"],
            capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return 0
    me = str(os.getpid())
    rows = [l.split() for l in out.splitlines()[1:]]
    # Client side of a connection: the NAME column is "client->server:port".
    return sum(1 for r in rows if len(r) > 8 and r[1] != me
               and f"->127.0.0.1:{port}" in r[8] and not r[0].startswith(("NovaMLX", "omlx", "python")))


def wait_idle(port: int, limit_s: float = 600) -> None:
    if os.environ.get("BENCH_NO_IDLE_WAIT") == "1":
        return
    deadline = time.time() + limit_s
    while other_clients(port) and time.time() < deadline:
        time.sleep(2)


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
    end = time.perf_counter()
    tokens = usage.get("completion_tokens") or chunks
    decode_s = (last - first) if first and last and last > first else 0.0
    return {
        "tokens": tokens,
        "ttft": (first - t0) if first else float("nan"),
        # First-to-last content chunk. Servers that buffer the stream (oMLX)
        # read high here; compare servers with e2e_tps.
        "decode_tps": (tokens - 1) / decode_s if decode_s else 0.0,
        # Request start to stream end, prefill included (short prompts: ~0.1 s).
        "e2e_tps": tokens / (end - t0) if end > t0 else 0.0,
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
    port = int(args.base.rsplit(":", 1)[-1].split("/")[0])
    results = []
    for i in range(args.runs):
        wait_idle(port)
        r = run_once(args.base, key, body)
        results.append(r)
        spec = f" spec={json.dumps(r['spec'])}" if r["spec"] else ""
        print(f"run{i + 1}: {r['tokens']} tok  ttft={r['ttft']:.2f}s  "
              f"decode={r['decode_tps']:.1f} e2e={r['e2e_tps']:.1f} tok/s{spec}", flush=True)
    med = statistics.median(r["decode_tps"] for r in results)
    e2e = statistics.median(r["e2e_tps"] for r in results)
    print(f"MEDIAN e2e={e2e:.1f} decode={med:.1f} tok/s  model={args.model} prompt={args.prompt} "
          f"extra={args.extra}")


if __name__ == "__main__":
    main()
