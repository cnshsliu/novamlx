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
	echo "round $round NovaMLX: $(timeout 600 Scripts/bench-decode.py --model "$NOVA_MODEL" --runs "$RUNS" --max-tokens 512 2>&1 | tail -1)"
	resume_others
	stop_nova
	( cd "$OMLX_SRC" && .venv/bin/omlx serve --model-dir "$OMLX_MODELS" --base-path "$OMLX_BASE" \
		--port 8765 --no-cache >/tmp/omlx-ab.log 2>&1 & )
	sleep 20
	NOVA_API_KEY=x Scripts/bench-decode.py --base http://localhost:8765 --model "$OMLX_MODEL" --runs 1 --max-tokens 64 >/dev/null 2>&1
	echo "round $round oMLX:    $(NOVA_API_KEY=x timeout 600 Scripts/bench-decode.py --base http://localhost:8765 --model "$OMLX_MODEL" --runs "$RUNS" --max-tokens 512 2>&1 | tail -1)"
done
stop_omlx
