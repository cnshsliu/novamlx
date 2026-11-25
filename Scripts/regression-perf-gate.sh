#!/bin/bash
# NovaMLX Mac-local regression + performance gate (default: core suite).
# Requires NovaMLX listening on :6590 / :6591 and the Swift toolchain (Xcode CLT).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SUITE="${SUITE:-core}"

export NOVA_API_KEY="${NOVA_API_KEY:-}"

exec swift "${ROOT}/Scripts/regression-perf-gate.swift" --suite "$SUITE" "$@"
