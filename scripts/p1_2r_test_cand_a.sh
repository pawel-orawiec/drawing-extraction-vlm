#!/usr/bin/env bash
# Spec P1.2r phase 4: candidate (a), frozen 2026-12-06, scored ONCE on the combined
# `test` root. Its command is the one scored on `dev` (artifacts/p1.2r/dev-gen/cand-a/
# run.json) with `--split test --allow-test` and the combined root. Waits for the
# phase-2 re-check (spec decision log 2026-12-06); without `--go` it only checks the
# adapter and prints the command. A scored run is never repeated; an interrupted one
# resumes in place.
# Usage: scripts/p1_2r_test_cand_a.sh [--go]
set -euo pipefail
cd "$(dirname "$0")/.."
bench=build/benchmarks/p1.0-combined-test
adapter=build/p1.2r/cand-a-2B/adapter
dir=artifacts/p1.2r/test/cand-a
log=build/p1_2r-test-cand-a.log
export UV_NO_SYNC=1
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$log"; }
# The adapter must be the one scored on dev.
sha256sum -c --quiet <<SUMS
6447ccdb8edde05b8d4bd2b465c9a290abe999e1a21cac68fe8234366ac50e19  $adapter/adapter_config.json
7304d5f25bfb422c01dd65765cbde2feb68e660b533459fc065388baba04d006  $adapter/adapter_model.safetensors
SUMS
cmd=(uv run --extra gpu --extra train drawing-predict --benchmark "$bench" --split test
  --allow-test --backend transformers --model Qwen/Qwen3.5-2B
  --revision 15852e8c16360a2fea060d615a32b45270f8a8fc --long-side 2560
  --adapter "$adapter" --merge-adapter --output "$dir")
if [ "${1:-}" != --go ]; then
  echo "adapter ok; would run (add --go):"; printf ' %q' "${cmd[@]}"; echo; exit 0
fi
[ -f "$dir/metrics.json" ] && { say "cand-a already scored on test; never again"; exit 1; }
[ -f "$dir/run.json" ] && cmd+=(--resume)
curl -s localhost:11434/api/generate -d '{"model":"qwen3.8:27b","keep_alive":0}' > /dev/null || true
say "start cand-a test"
"${cmd[@]}" >> "$log" 2>&1 || { say "fail cand-a test"; exit 1; }
uv run drawing-eval --benchmark "$bench" --split test --predictions "$dir/predictions" \
  --per-sheet "$dir/per_sheet.jsonl" --output "$dir/metrics.json" > /dev/null
say "done cand-a test"
