#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────
# NovaMLX Full Model Test Suite
#
# For each downloaded model (one loaded at a time; unloads any prior model first):
#   LLM/VLM:   4 tests — OpenAI non-stream/stream, Anthropic non-stream/stream
#   ASR:       2 tests — Audio transcription non-stream, Audio transcription stream
#   TTS:       1 test  — Audio speech synthesis (WAV response)
#   Image:     1 test  — Image generation (b64_json response)
#   Embedding: 1 test  — Embedding generation (float vector response)
#
# Usage:
#   ./Scripts/test-all-models.sh
# ──────────────────────────────────────────────────────────────────────
set -o pipefail

PORT="${PORT:-6590}"
ADMIN="${ADMIN:-6591}"
AUTH="${AUTH:-abcd1234}"
BASE="http://127.0.0.1:$PORT"
ADMIN_BASE="http://127.0.0.1:$ADMIN"

PASS=0; FAIL=0; SKIP=0
declare -a results
declare -a model_results

log_pass() { ((PASS++)); results+=("PASS  $1"); printf "\e[32m  ✓ %s\e[0m\n" "$1"; }
log_fail() { ((FAIL++)); results+=("FAIL  $1"); printf "\e[31m  ✗ %s: %s\e[0m\n" "$1" "${2:-}"; }
log_skip() { ((SKIP++)); results+=("SKIP  $1"); printf "\e[33m  − %s\e[0m\n" "$1"; }

# Generate base64 test audio (1s 16kHz mono 16-bit WAV, 440 Hz square wave:
# 18 samples at 16383 then 18 samples of silence, repeated).
make_test_wav_b64() {
    local period="" i
    for i in $(seq 18); do period+='\377\077'; done
    for i in $(seq 18); do period+='\000\000'; done
    {
        printf 'RIFF\044\175\000\000WAVEfmt \020\000\000\000\001\000\001\000\200\076\000\000\000\175\000\000\002\000\020\000data\000\175\000\000'
        for i in $(seq 445); do printf "$period"; done | head -c 32000
    } | base64
}
AUDIO_B64=$(make_test_wav_b64)

REGISTRY_DB="${REGISTRY_DB:-$HOME/.nova/nova_data.db}"

wait_for_model() {
    local model="$1" timeout="${2:-180}"
    for i in $(seq 1 $((timeout/2))); do
        local models=$(curl -sf "$BASE/v1/models" -H "Authorization: Bearer $AUTH" 2>/dev/null || echo '{"data":[]}')
        if echo "$models" | jq -e --arg m "$model" 'any(.data[]?; .id == $m)' >/dev/null 2>&1; then return 0; fi
        sleep 2
    done
    return 1
}

unload_all_loaded() {
    local loaded
    loaded=$(curl -sf "$BASE/v1/models" -H "Authorization: Bearer $AUTH" 2>/dev/null | \
        jq -r '[.data[]?.id] | join(" ")' 2>/dev/null || true)
    if [ -z "$loaded" ]; then return 0; fi
    for m in $loaded; do
        curl -sf -X POST "$ADMIN_BASE/admin/models/unload" \
            -H "Authorization: Bearer $AUTH" \
            -H "Content-Type: application/json" \
            -d "{\"modelId\":\"$m\"}" > /dev/null 2>&1 || true
    done
    sleep 2
}

load_timeout_for_model() {
    local model="$1"
    local size_gb
    size_gb=$(sqlite3 "$REGISTRY_DB" "SELECT round(size_bytes/1e9,1) FROM model_registry WHERE model_id='$model' LIMIT 1;" 2>/dev/null || echo "0")
    if awk -v s="${size_gb:-0}" 'BEGIN { exit !(s + 0 >= 20) }'; then
        echo 900
    elif awk -v s="${size_gb:-0}" 'BEGIN { exit !(s + 0 >= 10) }'; then
        echo 600
    else
        echo 300
    fi
}

printf "\n\e[1m══════════════════════════════════════════════════════\e[0m\n"
printf "\e[1m     NovaMLX Full Model Test Suite (%s)\e[0m\n" "$(date '+%H:%M')"
printf "\e[1m══════════════════════════════════════════════════════\e[0m\n\n"

# Health check
if ! curl -sf "$BASE/health" -o /dev/null 2>/dev/null; then
    log_fail "Server not reachable at $BASE"
    exit 1
fi
log_pass "Server health check"

# Get list of all downloaded models with type classification (registry DB + family)
# Get list of all downloaded models with type classification (registry DB + family)
REGISTRY_JSON='[]'
if [ -f "$REGISTRY_DB" ]; then
    REGISTRY_JSON=$(sqlite3 -json "$REGISTRY_DB" "SELECT model_id, model_type, family FROM model_registry" 2>/dev/null)
    [ -n "$REGISTRY_JSON" ] || REGISTRY_JSON='[]'
fi
DOWNLOADED=$(curl -sf "$ADMIN_BASE/admin/models" -H "Authorization: Bearer $AUTH" 2>/dev/null | \
    jq -r --argjson reg "$REGISTRY_JSON" '
    ($reg | map({key: .model_id, value: {t: (.model_type // ""), f: (.family // "")}}) | from_entries) as $r
    | def classify($mid; $family):
        ($r[$mid] // {t: "", f: ($family // "")}) as $e
        | ($e.f | if . == "" then ($family // "") else . end) as $fam
        | ($mid | ascii_downcase) as $low
        | if $e.t == "image" or ($fam | IN("flux", "stableDiffusion")) then "image"
          elif $e.t == "embedding" then "embedding"
          elif $e.t == "audio" or ($fam | IN("whisper", "qwen3Asr", "dotsTts", "qwen3Tts")) then
            (if $fam | IN("dotsTts", "qwen3Tts") then "tts" else "asr" end)
          elif $e.t == "vlm" then "vlm"
          elif ($low | contains("tts")) then "tts"
          elif any("asr", "whisper"; . as $k | $low | contains($k)) then "asr"
          elif any("sdxl", "stable-diffusion", "flux"; . as $k | $low | contains($k)) then "image"
          elif any("embedding", "embed", "bge-", "e5-"; . as $k | $low | contains($k)) then "embedding"
          else "llm" end;
    .[] | select(.downloaded) | "\(.id)|\(classify(.id; .family))"' 2>/dev/null)

if [ -z "$DOWNLOADED" ]; then
    log_fail "No downloaded models found"
    exit 1
fi

MODEL_COUNT=$(echo "$DOWNLOADED" | wc -l | tr -d ' ')
printf "Found \e[1m%d\e[0m models to test\n\n" "$MODEL_COUNT"

MODEL_IDX=0
for ENTRY in $DOWNLOADED; do
    MODEL="${ENTRY%|*}"
    MTYPE="${ENTRY##*|}"
    ((MODEL_IDX++))
    SHORT_NAME=$(echo "$MODEL" | sed 's|mlx-community/||;s|nightmedia/||;s|stabilityai/||' | cut -c1-45)

    printf "\e[1m─── [%d/%d] %s [%s] ───\e[0m\n" "$MODEL_IDX" "$MODEL_COUNT" "$SHORT_NAME" "$MTYPE"

    # 1. Unload any currently loaded model, then load target (single-model policy)
    printf "  Unloading prior models..."
    unload_all_loaded
    printf " done\n  Loading..."
    LOAD_TIMEOUT=$(load_timeout_for_model "$MODEL")
    LOAD_ERR=$(curl -sf -X POST "$ADMIN_BASE/admin/models/load" \
        -H "Authorization: Bearer $AUTH" \
        -H "Content-Type: application/json" \
        -d "{\"modelId\":\"$MODEL\"}" 2>&1)
    if [ $? -ne 0 ]; then
        printf " failed!\n"
        log_fail "$SHORT_NAME" "load request failed: ${LOAD_ERR:-unknown}"
        model_results+=("FAIL $SHORT_NAME [$MTYPE] (load failed)")
        continue
    fi

    if ! wait_for_model "$MODEL" "$LOAD_TIMEOUT"; then
        printf " timeout!\n"
        log_fail "$SHORT_NAME" "load timeout"
        model_results+=("FAIL $SHORT_NAME [$MTYPE] (load timeout)")
        continue
    fi
    printf " ✓\n"

    local_pass=0; local_fail=0; local_total=0

    if [ "$MTYPE" = "asr" ]; then
        # ── ASR Tests ──
        local_total=2

        # T1: Audio Transcription Non-Streaming
        result=$(curl -sf "$BASE/v1/audio/transcriptions" \
            -H "Content-Type: application/json" \
            -H "Authorization: Bearer $AUTH" \
            -d "{\"model\":\"$MODEL\",\"file\":\"$AUDIO_B64\",\"response_format\":\"json\"}" 2>/dev/null | \
            jq -e 'has("text")' 2>&1)
        if [ $? -eq 0 ]; then log_pass "Audio transcription"; ((local_pass++)); else log_fail "Audio transcription" "no text field: $result"; ((local_fail++)); fi

        # T2: Audio Transcription Streaming
        raw=$(curl -sf "$BASE/v1/audio/transcriptions" \
            -H "Content-Type: application/json" \
            -H "Authorization: Bearer $AUTH" \
            -d "{\"model\":\"$MODEL\",\"file\":\"$AUDIO_B64\",\"stream\":true}" 2>/dev/null)
        if [[ "$raw" == *data:* && "$raw" == *"[DONE]"* ]]; then log_pass "Audio transcription stream"; ((local_pass++)); else log_fail "Audio transcription stream" "missing data: or [DONE]"; ((local_fail++)); fi

    elif [ "$MTYPE" = "image" ]; then
        # ── Image Generation Tests ──
        local_total=1

        # T1: Image Generation (b64_json must decode to a PNG)
        b64=$(curl -sf "$BASE/v1/images/generations" \
            -H "Content-Type: application/json" \
            -H "Authorization: Bearer $AUTH" \
            -d "{\"model\":\"$MODEL\",\"prompt\":\"a red circle on white background\",\"n\":1,\"size\":\"256x256\",\"response_format\":\"b64_json\"}" 2>/dev/null | \
            jq -r '.data[0].b64_json // empty' 2>/dev/null)
        magic=$(printf '%s' "$b64" | base64 -d 2>/dev/null | head -c 4 | xxd -p)
        if [ "$magic" = "89504e47" ]; then log_pass "Image generation"; ((local_pass++)); else log_fail "Image generation" "no valid PNG in b64_json"; ((local_fail++)); fi

    elif [ "$MTYPE" = "tts" ]; then
        # ── TTS Tests ──
        local_total=1

        wav=$(mktemp)
        curl -sf "$BASE/v1/audio/speech" \
            -H "Content-Type: application/json" \
            -H "Authorization: Bearer $AUTH" \
            -d "{\"model\":\"$MODEL\",\"input\":\"Hello from NovaMLX.\",\"voice\":\"Tingting\",\"response_format\":\"wav\"}" -o "$wav" 2>/dev/null
        size=$(wc -c < "$wav" | tr -d ' '); magic=$(head -c 4 "$wav"); rm -f "$wav"
        if [ "$size" -gt 44 ] && [ "$magic" = "RIFF" ]; then log_pass "Audio speech synthesis"; ((local_pass++)); else log_fail "Audio speech synthesis" "not a WAV (${size} bytes)"; ((local_fail++)); fi

    elif [ "$MTYPE" = "embedding" ]; then
        # ── Embedding Tests ──
        local_total=1

        # T1: Embedding Generation
        result=$(curl -sf "$BASE/v1/embeddings" \
            -H "Content-Type: application/json" \
            -H "Authorization: Bearer $AUTH" \
            -d "{\"model\":\"$MODEL\",\"input\":\"hello world\"}" 2>/dev/null | \
            jq -e '.data[0] | .object == "embedding" and (.embedding | type == "array" and length > 0 and (.[0] | type == "number"))' 2>&1)
        if [ $? -eq 0 ]; then log_pass "Embedding generation"; ((local_pass++)); else log_fail "Embedding generation" "$result"; ((local_fail++)); fi

    else
        # ── LLM / VLM Tests ──
        local_total=4

        # T1: OpenAI Non-Streaming
        result=$(curl -sf "$BASE/v1/chat/completions" \
            -H "Content-Type: application/json" \
            -H "Authorization: Bearer $AUTH" \
            -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 2+2? Answer briefly.\"}],\"max_tokens\":100}" 2>/dev/null | \
            jq -e '(.choices[0].finish_reason | IN("stop", "length")) and .usage.completion_tokens > 0' 2>&1)
        if [ $? -eq 0 ]; then log_pass "OpenAI non-stream"; ((local_pass++)); else log_fail "OpenAI non-stream" "$result"; ((local_fail++)); fi

        # T2: OpenAI Streaming
        result=$(curl -sf "$BASE/v1/chat/completions" \
            -H "Content-Type: application/json" \
            -H "Authorization: Bearer $AUTH" \
            -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 2+2? Answer briefly.\"}],\"max_tokens\":100,\"stream\":true}" 2>/dev/null | \
            sed -n 's/^[[:space:]]*data: //p' | grep -v '^\[DONE\]' | \
            jq -Rne '[inputs | fromjson?] | any(.[]; .choices[0].finish_reason) and any(.[]; .choices[0].delta.content | . != null and . != "")' 2>&1)
        if [ $? -eq 0 ]; then log_pass "OpenAI streaming"; ((local_pass++)); else log_fail "OpenAI streaming" "$result"; ((local_fail++)); fi

        # T3: Anthropic Non-Streaming
        result=$(curl -sf "$BASE/v1/messages" \
            -H "Content-Type: application/json" \
            -H "Authorization: Bearer $AUTH" \
            -H "anthropic-version: 2023-06-01" \
            -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 2+2? Answer briefly.\"}],\"max_tokens\":100}" 2>/dev/null | \
            jq -e '(.stop_reason | IN("stop", "end_turn", "max_tokens", "length")) and ((.content // []) | length > 0)' 2>&1)
        if [ $? -eq 0 ]; then log_pass "Anthropic non-stream"; ((local_pass++)); else log_fail "Anthropic non-stream" "$result"; ((local_fail++)); fi

        # T4: Anthropic Streaming
        raw=$(curl -sf "$BASE/v1/messages" \
            -H "Content-Type: application/json" \
            -H "Authorization: Bearer $AUTH" \
            -H "anthropic-version: 2023-06-01" \
            -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 2+2? Answer briefly.\"}],\"max_tokens\":100,\"stream\":true}" 2>/dev/null)
        if [[ "$raw" == *message_stop* && ( "$raw" == *text_delta* || "$raw" == *thinking_delta* ) ]]; then log_pass "Anthropic streaming"; ((local_pass++)); else log_fail "Anthropic streaming" "text/stop events missing (raw_len=${#raw})"; ((local_fail++)); fi
    fi

    # 3. Unload
    curl -sf -X POST "$ADMIN_BASE/admin/models/unload" \
        -H "Authorization: Bearer $AUTH" \
        -H "Content-Type: application/json" \
        -d "{\"modelId\":\"$MODEL\"}" > /dev/null 2>&1
    printf "  Unloaded\n"

    # Model summary
    if [ $local_fail -eq 0 ]; then
        model_results+=("PASS $SHORT_NAME [$MTYPE] ($local_pass/$local_total)")
    else
        model_results+=("FAIL $SHORT_NAME [$MTYPE] ($local_pass/$local_total passed)")
    fi
    printf "\n"
done

# ── Summary ───────────────────────────────────────────────────────────
printf "\e[1m══════════════════════════════════════════════════════\e[0m\n"
printf "  PASS: %d  FAIL: %d  SKIP: %d  Total: %d\n" "$PASS" "$FAIL" "$SKIP" "$((PASS+FAIL+SKIP))"
printf "\e[1m══════════════════════════════════════════════════════\e[0m\n\n"

printf "\e[1mPer-model results:\e[0m\n"
for r in "${model_results[@]}"; do
    if [[ "$r" == FAIL* ]]; then
        printf "\e[31m  %s\e[0m\n" "$r"
    else
        printf "\e[32m  %s\e[0m\n" "$r"
    fi
done

if [ "$FAIL" -gt 0 ]; then
    printf "\n\e[31m\e[1m  %d FAILED\e[0m\n\n" "$FAIL"
    exit 1
else
    printf "\n\e[32m\e[1m  ALL PASSED\e[0m\n\n"
fi
