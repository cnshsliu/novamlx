#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────
# NovaMLX Gemma4 VLM Inference E2E Quick Test
#
# Usage:
#   ./Scripts/test-gemma4-e2e.sh              # default model + port
#   PORT=6592 ./Scripts/test-gemma4-e2e.sh    # test against specific port
#   ./Scripts/test-gemma4-e2e.sh --ci         # exit 1 on any failure
#
# No swift build. Pure curl + jq. Runs in ~30 seconds.
# ──────────────────────────────────────────────────────────────────────

MODEL="${MODEL:-mlx-community/gemma-4-26b-a4b-it-4bit}"
PORT="${PORT:-6590}"
AUTH="${AUTH:-abcd1234}"
BASE="http://127.0.0.1:$PORT"
CI_MODE="${1:-}"

PASS=0; FAIL=0; SKIP=0
results=()

log_pass() { ((PASS++)); results+=("PASS  $1"); printf "\e[32m  ✓ %s\e[0m\n" "$1"; }
log_fail() { ((FAIL++)); results+=("FAIL  $1"); printf "\e[31m  ✗ %s\e[0m\n" "$1"; [ "$CI_MODE" = "--ci" ] && exit 1; }
log_skip() { ((SKIP++)); results+=("SKIP  $1"); printf "\e[33m  − %s\e[0m\n" "$1"; }

printf "\n\e[1mNovaMLX Gemma4 VLM E2E Quick Test\e[0m\n"
printf "  Server: %s  Model: %s\n\n" "$BASE" "$MODEL"

# ── Health check ──────────────────────────────────────────────────────
health=$(curl -sf "$BASE/health" -o /dev/null -w '%{http_code}' 2>/dev/null || true)
if [ "$health" != "200" ]; then log_fail "Server not reachable at $BASE"; exit 1; fi
log_pass "Server health check"

# ── Helper: post JSON ───────────────────────────────────────────────
api_post() {
    local endpoint=$1 body=$2
    curl -sf "$BASE$endpoint" \
        -H "Content-Type: application/json" \
        -H "Authorization: Bearer $AUTH" \
        -H "anthropic-version: 2023-06-01" \
        -d "$body" 2>/dev/null
}

api_stream() {
    local endpoint=$1 body=$2
    curl -sf "$BASE$endpoint" \
        -H "Content-Type: application/json" \
        -H "Authorization: Bearer $AUTH" \
        -H "anthropic-version: 2023-06-01" \
        -d "$body" 2>&1
}

# jq -e exits non-zero when the assertion expression is false/null.
jcheck() { jq -e "$1" >/dev/null 2>&1; }
# SSE stream → JSON array of parsed `data:` payloads (bad lines skipped).
sse_events() { sed -n 's/^[[:space:]]*data: //p' | grep -v '^\[DONE\]' | jq -Rs '[split("\n")[] | fromjson?]'; }

# ── T1: OpenAI Non-Streaming ──────────────────────────────────────────
printf "  T1-T10 running..."
api_post "/v1/chat/completions" \
    "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 2+2?\"}],\"max_tokens\":100}" | \
    jcheck '.choices[0].finish_reason == "stop" and .usage.completion_tokens > 5' \
    && log_pass "T1: OpenAI non-stream" || log_fail "T1: OpenAI non-stream"

# ── T2: OpenAI Streaming ──────────────────────────────────────────────
api_stream "/v1/chat/completions" \
    "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 2+2?\"}],\"max_tokens\":100,\"stream\":true}" | \
    sse_events | jcheck 'any(.[]; .choices[0].finish_reason) and any(.[]; .choices[0].delta.content | . != null and . != "")' \
    && log_pass "T2: OpenAI streaming" || log_fail "T2: OpenAI streaming"

# ── T3: Anthropic Non-Streaming ────────────────────────────────────────
api_post "/v1/messages" \
    "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 2+2?\"}],\"max_tokens\":100}" | \
    jcheck '.stop_reason == "stop" and any(.content[]?; .type == "text")' \
    && log_pass "T3: Anthropic non-stream" || log_fail "T3: Anthropic non-stream"

# ── T4: Anthropic Streaming ───────────────────────────────────────────
t4=$(api_stream "/v1/messages" \
    "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 2+2?\"}],\"max_tokens\":100,\"stream\":true}")
[[ "$t4" == *text_delta* && "$t4" == *message_stop* ]] \
    && log_pass "T4: Anthropic streaming" || log_fail "T4: Anthropic streaming"

# ── T5: enable_thinking=false ─────────────────────────────────────────
api_post "/v1/chat/completions" \
    "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 2+2?\"}],\"max_tokens\":100,\"enable_thinking\":false}" | \
    jcheck '(.choices[0].message.content // "") | length > 0' \
    && log_pass "T5: thinking=false" || log_fail "T5: thinking=false"

# ── T6: Multi-Turn ────────────────────────────────────────────────────
api_post "/v1/chat/completions" \
    "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"My name is Alice.\"},{\"role\":\"assistant\",\"content\":\"Hello Alice!\"},{\"role\":\"user\",\"content\":\"What is my name?\"}],\"max_tokens\":100}" | \
    jcheck '.choices[0].message | ((.content // "") + " " + (.reasoning_content // "")) | ascii_downcase | contains("alice")' \
    && log_pass "T6: multi-turn (remembers Alice)" || log_fail "T6: multi-turn"

# ── T7: System Message ────────────────────────────────────────────────
api_post "/v1/chat/completions" \
    "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"system\",\"content\":\"You are a calculator. Only output numbers.\"},{\"role\":\"user\",\"content\":\"What is 2+2?\"}],\"max_tokens\":50}" | \
    jcheck '.choices[0].finish_reason | IN("stop", "length")' \
    && log_pass "T7: system message" || log_fail "T7: system message"

# ── T8: Temperature=0 Greedy ──────────────────────────────────────────
api_post "/v1/chat/completions" \
    "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"What is the capital of France?\"}],\"max_tokens\":100,\"temperature\":0}" | \
    jcheck '(.choices[0].message.content // "") | ascii_downcase | contains("paris")' \
    && log_pass "T8: greedy temp=0" || log_fail "T8: greedy temp=0"

# ── T9: No Infinite Loop ──────────────────────────────────────────────
api_post "/v1/chat/completions" \
    "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hello.\"}],\"max_tokens\":30}" | \
    jcheck '.choices[0].finish_reason | IN("stop", "length")' \
    && log_pass "T9: stop works" || log_fail "T9: stop works"

# ── T10: No raw <think tags in content ────────────────────────────────
api_post "/v1/chat/completions" \
    "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Think step by step: what is 3*7?\"}],\"max_tokens\":200}" | \
    jcheck '(.choices[0].message.content // "") as $c | ($c | contains("<think") | not) and ($c | contains("</think") | not) and (.choices | length > 0)' \
    && log_pass "T10: no raw <think tags" || log_fail "T10: raw <think tags leaked"

# ── Summary ───────────────────────────────────────────────────────────
printf "\n\e[1m─────────────────────────────────\e[0m\n"
printf "  PASS: %d  FAIL: %d  SKIP: %d  Total: %d\n" "$PASS" "$FAIL" "$SKIP" "$((PASS+FAIL+SKIP))"
printf "\e[1m─────────────────────────────────\e[0m\n\n"
for r in "${results[@]}"; do printf "  %s\n" "$r"; done

if [ "$FAIL" -gt 0 ]; then
    printf "\n\e[31m\e[1m  %d FAILED\e[0m\n\n" "$FAIL"
    [ "$CI_MODE" = "--ci" ] && exit 1
else
    printf "\n\e[32m\e[1m  ALL PASSED\e[0m\n\n"
fi
