#!/usr/bin/env bash
# Test-split runs of the 4B comparison (window 2026-12-05): the fine-tuned 4B (run-1
# LoRA merged, the form frozen on 2026-11-28 and confirmed by the owner on 2026-12-05)
# and the raw 4B (its frozen P1.1 configuration). Each runs once with its dev command,
# `--split test --allow-test` and the combined root, then is scored. A run with
# metrics.json is skipped; an interrupted drawing-predict run resumes in place.
# raw-9b (owner, 2026-12-05) is the raw Qwen3.5-9B at its frozen P1.1 configuration,
# run the same way; it is never part of the default.
# Usage: scripts/test_runs_4b.sh [student-4b|raw-4b|raw-9b ...]   (default: the two 4B)
set -euo pipefail
bench=build/benchmarks/p1.0-combined-test
model=Qwen/Qwen3.5-4B
rev=851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
adapter=build/p1.2/r1/adapter
log=build/test-runs-4b.log
export UV_NO_SYNC=1
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$log"; }
# The adapter must be the one scored on dev (artifacts/p1.2/dev/qwen3.5-4b-r1/2560).
check_adapter() {
  sha256sum -c --quiet <<EOF
bb8631768dbe85bfbb15599dabcfbe5de0101d66939855a18b5231f955b6a300  $adapter/adapter_config.json
78a751a550de2c74ca5fe9e900a8af7b49e46e4d6e8de24291f2c9e201eb30f8  $adapter/adapter_model.safetensors
EOF
}
dir_of() {
  case "$1" in
    student-4b) echo artifacts/p1.2/test/qwen3.5-4b-r1-merged/2560 ;;
    raw-4b) echo artifacts/p1.1/test/qwen3.5-4b/2560 ;;
    raw-9b) echo artifacts/p1.1/test/qwen3.5-9b/2560 ;;
  esac
}
run() { # name dir
  local extra=() model=$model rev=$rev
  [ "$1" = raw-9b ] && { model=Qwen/Qwen3.5-9B; rev=c202236235762e1c871ad0ccb60c8ee5ba337b9a; }
  [ "$1" = student-4b ] && { check_adapter; extra=(--adapter "$adapter" --merge-adapter); }
  uv run --extra gpu drawing-predict --benchmark "$bench" --split test --allow-test \
    --backend transformers --model "$model" --revision "$rev" --long-side 2560 \
    --output "$2" "${extra[@]}"
  uv run drawing-eval --benchmark "$bench" --predictions "$2/predictions" --split test \
    --per-sheet "$2/per_sheet.jsonl" --output "$2/metrics.json" > /dev/null
}
for name in "${@:-student-4b raw-4b}"; do
  for one in $name; do
    dir=$(dir_of "$one")
    [ -f "$dir/metrics.json" ] && { say "skip $one (scored)"; continue; }
    say "start $one"
    if run "$one" "$dir" >> "$log" 2>&1; then say "done $one"; else say "fail $one"; exit 1; fi
  done
done
