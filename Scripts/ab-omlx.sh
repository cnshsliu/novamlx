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

for round in $(seq 1 "$ROUNDS"); do
	stop_omlx
	open dist/NovaMLX.app; sleep 14
	key=$(sqlite3 ~/.nova/nova_config.db "select raw_key from api_keys where is_enabled=1 limit 1;")
	curl -s --max-time 600 -X POST -H "Authorization: Bearer $key" -H "Content-Type: application/json" \
		-d "{\"modelId\":\"$NOVA_MODEL\"}" http://localhost:6591/admin/models/load >/dev/null
	Scripts/bench-decode.py --model "$NOVA_MODEL" --runs 1 --max-tokens 64 >/dev/null 2>&1
	echo "round $round NovaMLX: $(Scripts/bench-decode.py --model "$NOVA_MODEL" --runs "$RUNS" --max-tokens 512 2>&1 | tail -1)"
	stop_nova
	( cd "$OMLX_SRC" && .venv/bin/omlx serve --model-dir "$OMLX_MODELS" --base-path "$OMLX_BASE" \
		--port 8765 --no-cache >/tmp/omlx-ab.log 2>&1 & )
	sleep 20
	NOVA_API_KEY=x Scripts/bench-decode.py --base http://localhost:8765 --model "$OMLX_MODEL" --runs 1 --max-tokens 64 >/dev/null 2>&1
	echo "round $round oMLX:    $(NOVA_API_KEY=x Scripts/bench-decode.py --base http://localhost:8765 --model "$OMLX_MODEL" --runs "$RUNS" --max-tokens 512 2>&1 | tail -1)"
done
stop_omlx
