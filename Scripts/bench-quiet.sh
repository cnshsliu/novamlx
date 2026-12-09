#!/usr/bin/env bash
# Run Scripts/bench-decode.py with other NovaMLX clients paused.
#
#   Scripts/bench-quiet.sh [bench-decode.py args...]
#
# Before each run every process holding a connection to port 6590 (other than
# NovaMLX itself and this benchmark) is SIGSTOPped once the server has no
# request in flight, and resumed right after the run. New client processes
# started meanwhile are caught on the next run. Resumes on any exit.
set -uo pipefail
cd "$(dirname "$0")/.."
export BENCH_NO_IDLE_WAIT=1
PAUSED=""
resume() { [ -n "$PAUSED" ] && kill -CONT $PAUSED 2>/dev/null; PAUSED=""; true; }
trap resume EXIT INT TERM HUP

active() {
	curl -s --max-time 5 http://localhost:6590/v1/stats |
		python3 -c "import json,sys; print(json.load(sys.stdin).get('session',{}).get('activeRequests',0))" 2>/dev/null || echo 0
}
clients() {
	lsof -nP -iTCP:6590 -sTCP:ESTABLISHED 2>/dev/null |
		awk 'NR>1 && $1 !~ /^(NovaMLX|Python|python)/ {print $2}' | sort -u
	pgrep -f "rufang/crawler" 2>/dev/null
}

runs=3
args=()
while [ $# -gt 0 ]; do
	case "$1" in
		--runs) runs="$2"; shift 2 ;;
		*) args+=("$1"); shift ;;
	esac
done

for i in $(seq 1 "$runs"); do
	# Stop clients first so no new request starts, then wait for the one in
	# flight to finish (it holds the GPU), then measure.
	PAUSED=$(clients | sort -u | tr '\n' ' ')
	[ -n "$PAUSED" ] && kill -STOP $PAUSED 2>/dev/null
	for _ in $(seq 1 300); do [ "$(active)" = "0" ] && break; sleep 1; done
	# Clients may spawn new processes mid-run; keep pausing them.
	( while true; do
		more=$(clients | sort -u | tr '\n' ' ')
		[ -n "$more" ] && kill -STOP $more 2>/dev/null
		echo "$more" >> /tmp/bench-quiet-paused.$$
		sleep 0.5
	  done ) &
	watcher=$!
	timeout 300 Scripts/bench-decode.py --runs 1 "${args[@]}" 2>&1 | grep '^run1' | sed "s/^run1/run$i/"
	kill $watcher 2>/dev/null; wait $watcher 2>/dev/null
	PAUSED="$PAUSED $(cat /tmp/bench-quiet-paused.$$ 2>/dev/null | tr '\n' ' ')"
	rm -f /tmp/bench-quiet-paused.$$
	resume
	sleep 2
done
