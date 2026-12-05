#!/usr/bin/env bash
# Test-split runs of the frozen P1.3 and P2.2b configurations (window 2026-12-04,
# after P1.0 acceptance): E0 and E2 at C = 32 (the P1.3 accuracy criterion compares
# these two), then E2 with the INT8 vision attention at C = 1 and C = 32 (P2.2b).
# Each configuration is scored once on the combined test root; every sheet gets one
# timed answer (--timed = number of sheets). Same flags as the dev runs otherwise.
# A configuration with metrics.json is skipped. A crashed one (no metrics.json, so
# no score) is moved aside and retried once.
# Usage: scripts/test_runs_p1_3_p2_2.sh [e0|e2|int8-c1|int8-c32 ...]   (default: all)
set -euo pipefail
bench=build/benchmarks/p1.0-combined-test
n=$(wc -l < "$bench/manifest.jsonl")
bf16=build/p1.3/ckpt/qwen3.5-2b-r1-merged
w4=build/p1.3/ckpt/qwen3.5-2b-r1-merged-w4a16
servers=build/p1.3/servers
log=build/test-runs-p1_3_p2_2.log
export UV_NO_SYNC=1 # the gpu and train extras are installed beforehand (E0 needs fla-core)
uv run python -c "import fla" || { echo "fla-core missing: E0 would use the slow fallback"; exit 1; }
mkdir -p "$servers"
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$log"; }
gpu_idle() {
  for _ in $(seq 120); do
    # Busy = a process holding >= 1 GiB; a desktop browser's few MiB do not count.
    [ -z "$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits \
      | awk '$1 >= 1024')" ] && return 0; sleep 1
  done
  say "GPU still busy"; return 1
}
score() {
  uv run drawing-eval --benchmark "$bench" --predictions "$1/predictions" --split test --per-sheet "$1/per_sheet.jsonl" \
    --output "$1/metrics.json" > /dev/null
}
attempt() { # name dir
  local name="$1" dir="$2" rc=0
  case "$name" in
    e0) uv run drawing-serve-bench --engine torch --checkpoint "$bf16" --benchmark "$bench" \
          --split test --allow-test --allow-truncated --concurrency 32 --max-batch 19 --timed "$n" \
          --output "$dir" && score "$dir" ;;
    e2) local srv="$servers/test-e2-c32-$(date +%s)"
        scripts/p1_3_serve.sh "$w4" 32 "$srv" || return 1
        uv run drawing-serve-bench --engine vllm --checkpoint "$w4" --benchmark "$bench" \
          --split test --allow-test --allow-truncated --concurrency 32 --timed "$n" \
          --server-info "$srv/server.json" --output "$dir" || rc=$?
        cp "$srv/server.json" "$srv/server.log" "$dir/" 2>/dev/null || true
        local pid; pid=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['pid'])" "$srv/server.json")
        kill -- "-$pid" 2>/dev/null || kill "$pid" 2>/dev/null || true
        gpu_idle
        [ "$rc" = 0 ] && score "$dir" ;;
    int8-c1|int8-c32)
        DX_BENCH="$bench" DX_SPLIT=test scripts/p2_2_serve_run.sh int8 "${name#int8-c}" "$dir" \
          --split test --allow-test --allow-truncated --timed "$n" ;;
  esac
}
dir_of() {
  case "$1" in
    e0) echo artifacts/p1.3/test/e0-torch-bf16/2b/c32 ;;
    e2) echo artifacts/p1.3/test/e2-vllm-w4a16/2b/c32 ;;
    int8-c1) echo artifacts/p2.2/test/int8-c1 ;;
    int8-c32) echo artifacts/p2.2/test/int8-c32 ;;
  esac
}
for name in "${@:-e0 e2 int8-c1 int8-c32}"; do
  for one in $name; do
    dir=$(dir_of "$one")
    [ -f "$dir/metrics.json" ] && { say "skip $one (scored)"; continue; }
    for try in 1 2; do
      gpu_idle
      [ -e "$dir" ] && mv "$dir" "$dir.failed-$(date +%s)"
      mkdir -p "$(dirname "$dir")"
      say "start $one try $try"
      if attempt "$one" "$dir" >> "$log" 2>&1; then say "done $one"; break; fi
      say "fail $one try $try"
      [ "$try" = 2 ] && say "giving up on $one"
    done
  done
done
