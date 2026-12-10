#!/usr/bin/env bash
# Alternate NovaMLX and oMLX on the same machine, model files and prompt, one
# server running at a time, so background load hits both equally.
#
#   Scripts/ab-omlx.sh [rounds=3] [runs_per_round=3]
#
# Needs: dist/NovaMLX.app (Release), an oMLX checkout with .venv at $OMLX_SRC
# (default /tmp/omlx-src), its model dir $OMLX_MODELS with a symlink named
# Qwen4-35B-A3B-4bit-text, and $OMLX_BASE holding model_settings.json with
# DFlash on for that model. Prints one MEDIAN line per server per round.
set -uo pipefail
cd "$(dirname "$0")/.."
# This script pauses other clients itself; bench-decode must not wait on them.
export BENCH_NO_IDLE_WAIT=1
ROUNDS="${1:-3}"
RUNS="${2:-3}"
OMLX_SRC="${OMLX_SRC:-/tmp/omlx-src}"
OMLX_MODELS="${OMLX_MODELS:-/tmp/omlx-models}"
OMLX_BASE="${OMLX_BASE:-/tmp/omlx-base}"
NOVA_MODEL="mlx-community/Qwen4-35B-A3B-4bit-text"
OMLX_MODEL="Qwen4-35B-A3B-4bit-text"

stop_omlx() {
	pkill -f "omlx serve" 2>/dev/null
	local pid
	pid=$(lsof -tnP -iTCP:8765 -sTCP:LISTEN 2>/dev/null) && kill $pid 2>/dev/null
	sleep 4
}
stop_nova() { killall NovaMLX 2>/dev/null; sleep 5; }

PROMPTS="${A_B_PROMPTS:-code prose}"
LOG=~/.nova/novamlx.log

# DFlash rounds NovaMLX logged since line $1: acceptance and mean round time.
nova_rounds() {
	python3 - "$1" "$LOG" <<'PY'
import re, sys
start, path = int(sys.argv[1]), sys.argv[2]
acc = ver = n = 0
round_ms = verify_ms = draft_ms = 0.0
with open(path, errors="replace") as f:
    for i, line in enumerate(f, 1):
        if i <= start or "[DFlash:" not in line:
            continue
        d = dict(re.findall(r"(\w+)=(\d+(?:\.\d+)?)", line))
        if "accepted" not in d or "verified" not in d:
            continue
        acc += int(d["accepted"]); ver += int(d["verified"])
        round_ms += float(d.get("roundMs", 0)); verify_ms += float(d.get("verifyMs", 0))
        draft_ms += float(d.get("draftMs", 0)); n += 1
if n == 0:
    print("rounds=0 (no DFlash lines)")
else:
    print(f"rounds={n} accept={acc}/{ver} ({100 * acc / max(ver, 1):.1f}%) "
          f"round={round_ms / n:.1f}ms verify={verify_ms / n:.1f}ms draft={draft_ms / n:.1f}ms")
PY
}

# oMLX's own summary lines of the 512-token runs (last $1 of them).
omlx_rounds() {
	python3 - "$OMLX_BASE/logs/server.log" "$1" <<'PY'
import re, sys
lines = [l for l in open(sys.argv[1], errors="replace") if "MTP[" in l and "tokens=512 " in l][-int(sys.argv[2]):]
cyc = acc = ver = 0
ms = 0.0
for l in lines:
    m = re.search(r"cycles=(\d+).*?accept=(\d+)/(\d+).*?backbone=([\d.]+)ms", l)
    if not m:
        continue
    cyc += 1; acc += int(m[2]); ver += int(m[3]); ms += float(m[4])
if cyc == 0:
    print("rounds=0 (no MTP summary)")
else:
    print(f"rounds={cyc} accept={acc}/{ver} ({100 * acc / max(ver, 1):.1f}%) "
          f"backbone={ms / cyc:.0f}ms per 512-token run")
PY
}

# Other clients of the NovaMLX port (e.g. a crawler) share the GPU while
# NovaMLX is measured but not while oMLX is (NovaMLX is stopped then). Pause
# them for the NovaMLX window and resume after.
others() {
	lsof -nP -iTCP:6590 -sTCP:ESTABLISHED 2>/dev/null |
		awk 'NR>1 && $1 !~ /^(NovaMLX|python|Python)/ {print $2}' | sort -u
}
PAUSED=""
# Stop other clients only between their requests: wait until the server has
# no request in flight, then SIGSTOP them so they cannot start a new one.
busy() { curl -s --max-time 5 http://localhost:6590/v1/stats | python3 -c "import json,sys; print(json.load(sys.stdin).get('session',{}).get('activeRequests',0))" 2>/dev/null || echo 0; }
pause_others() {
	local pids
	pids=$(pgrep -f "rufang/crawler" | tr '\n' ' ')
	[ -z "$pids" ] && return 0
	for _ in $(seq 1 60); do
		[ "$(busy)" = "0" ] && break
		sleep 1
	done
	kill -STOP $pids 2>/dev/null && PAUSED="$pids"
	true
}
resume_others() { [ -n "$PAUSED" ] && kill -CONT $PAUSED 2>/dev/null; PAUSED=""; true; }
# Resume paused clients however the script ends (normal exit, Ctrl-C, kill).
trap resume_others EXIT INT TERM HUP

for round in $(seq 1 "$ROUNDS"); do
	stop_omlx
	open dist/NovaMLX.app; sleep 14
	key=$(sqlite3 ~/.nova/nova_config.db "select raw_key from api_keys where is_enabled=1 limit 1;")
	curl -s --max-time 600 -X POST -H "Authorization: Bearer $key" -H "Content-Type: application/json" \
		-d "{\"modelId\":\"$NOVA_MODEL\"}" http://localhost:6591/admin/models/load >/dev/null
	sleep 3; pause_others
	Scripts/bench-decode.py --model "$NOVA_MODEL" --runs 1 --max-tokens 64 >/dev/null 2>&1
	for prompt in $PROMPTS; do
		mark=$(wc -l < "$LOG")
		echo "round $round NovaMLX: $(timeout 600 Scripts/bench-decode.py --model "$NOVA_MODEL" --runs "$RUNS" --max-tokens 512 --prompt "$prompt" 2>&1 | tail -1)"
		echo "  nova $prompt: $(nova_rounds "$mark")"
	done
	resume_others
	stop_nova
	( cd "$OMLX_SRC" && .venv/bin/omlx serve --model-dir "$OMLX_MODELS" --base-path "$OMLX_BASE" \
		--port 8765 --no-cache >/tmp/omlx-ab.log 2>&1 & )
	sleep 20
	NOVA_API_KEY=x Scripts/bench-decode.py --base http://localhost:8765 --model "$OMLX_MODEL" --runs 1 --max-tokens 64 >/dev/null 2>&1
	for prompt in $PROMPTS; do
		echo "round $round oMLX:    $(NOVA_API_KEY=x timeout 600 Scripts/bench-decode.py --base http://localhost:8765 --model "$OMLX_MODEL" --runs "$RUNS" --max-tokens 512 --prompt "$prompt" 2>&1 | tail -1)"
	done
	echo "  omlx: $(omlx_rounds "$RUNS") (last $RUNS 512-token runs)"
done
stop_omlx
