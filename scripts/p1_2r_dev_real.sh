#!/usr/bin/env bash
# Spec P1.2r phase 1: six frozen setups on the 20 real `dev` sheets only (a root
# built from the human lock alone). Each setup is skipped when scored, resumed when
# interrupted. Usage: scripts/p1_2r_dev_real.sh [teacher|raw-2b|student-2b|raw-4b|student-4b|raw-9b ...]
set -euo pipefail
cd "$(dirname "$0")/.."
bench=build/benchmarks/p1.0-human-dev
out=artifacts/p1.2r/dev-real
log=build/p1_2r-dev-real.log
export UV_NO_SYNC=1
R2=15852e8c16360a2fea060d615a32b45270f8a8fc
R4=851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
R9=c202236235762e1c871ad0ccb60c8ee5ba337b9a
U=(uv run --extra gpu --extra train)
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$log"; }
[ -f "$bench/manifest.jsonl" ] || uv run drawing-build-benchmark \
  --lock benchmarks/frozen/p1.0-human-v1.lock.json --split dev --output "$bench"
args_of() {
  case "$1" in
    teacher) echo "--backend ollama --model qwen3.8:27b --long-side 3307" ;;
    raw-2b) echo "--backend transformers --model Qwen/Qwen3.5-2B --revision $R2 --long-side 2560" ;;
    student-2b) echo "--backend transformers --model Qwen/Qwen3.5-2B --revision $R2 --long-side 2560 --adapter build/p1.2/r1-2B/adapter --merge-adapter" ;;
    raw-4b) echo "--backend transformers --model Qwen/Qwen3.5-4B --revision $R4 --long-side 2560" ;;
    student-4b) echo "--backend transformers --model Qwen/Qwen3.5-4B --revision $R4 --long-side 2560 --adapter build/p1.2/r1/adapter --merge-adapter" ;;
    raw-9b) echo "--backend transformers --model Qwen/Qwen3.5-9B --revision $R9 --long-side 2560" ;;
    *) echo "unknown setup $1" >&2; return 1 ;;
  esac
}
for name in ${@:-teacher raw-2b student-2b raw-4b student-4b raw-9b}; do
  dir=$out/$name
  [ -f "$dir/metrics.json" ] && { say "skip $name (scored)"; continue; }
  read -ra a <<< "$(args_of "$name")"
  # ollama keeps the teacher in GPU memory for minutes; free it before a local model.
  [ "$name" != teacher ] && curl -s localhost:11434/api/generate \
    -d '{"model":"qwen3.8:27b","keep_alive":0}' > /dev/null || true
  for try in 1 2; do
    resume=(); [ -f "$dir/run.json" ] && resume=(--resume)
    say "start $name try $try"
    if "${U[@]}" drawing-predict --benchmark "$bench" --split dev --output "$dir" "${a[@]}" \
        "${resume[@]}" >> "$log" 2>&1; then break; fi
    say "fail $name try $try"; [ "$try" = 2 ] && continue 2
  done
  uv run drawing-eval --benchmark "$bench" --split dev --predictions "$dir/predictions" \
    --output "$dir/metrics.json" --per-sheet "$dir/per_sheet.jsonl" > /dev/null
  say "done $name"
done
