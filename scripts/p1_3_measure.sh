#!/usr/bin/env bash
# P1.3 dev measurements (spec P1.3, brief p1-3-measure): E0/E1/E2 x C in {1, 8, 32},
# each scored, then first-token parity of E1 and E2 against E0 on 50 sheets.
# Usage: scripts/p1_3_measure.sh MODEL [official]
#   MODEL = 2b or 4b (checkpoints in build/p1.3/ckpt). With `official`: only the
#   official-recipe W4A16 variant (brief phase 3) at C = 1 and 32, plus its parity.
# Resumable: a configuration with metrics.json is skipped; a failed one is moved
# to <dir>.failed-<time> and retried once. Writes artifacts/p1.3/<engine>/<model>/c<C>/.
set -euo pipefail
model="$1"; variant="${2:-}"
bench=build/benchmarks/p1.0-dev
bf16=build/p1.3/ckpt/qwen3.5-${model}-r1-merged
w4=build/p1.3/ckpt/qwen3.5-${model}-r1-merged-w4a16
out=artifacts/p1.3
servers=build/p1.3/servers
log=build/p1.3/measure-${model}.log
# E0 is PyTorch BF16 with fla-core's DeltaNet kernels (spec P1.3, Engines):
# fla-core lives in the `train` extra, so both extras are needed.
uv sync --extra gpu --extra train -q
export UV_NO_SYNC=1 # keep both extras installed between steps
uv run python -c "import fla" || { echo "fla-core missing: E0 would use the slow fallback"; exit 1; }
mkdir -p "$servers"

say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$log"; }

gpu_idle() { # wait until no compute process holds the GPU
  for _ in $(seq 120); do
    [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && return 0
    sleep 1
  done
  say "GPU still busy"; return 1
}

stop_server() {
  local pid; pid=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['pid'])" "$1/server.json")
  kill -- "-$pid" 2>/dev/null || kill "$pid" 2>/dev/null || true
  gpu_idle
}

score() {
  uv run drawing-eval --benchmark "$bench" --predictions "$1/predictions" --split dev \
    --output "$1/metrics.json" > /dev/null
}

attempt() { # engine ckpt C dir [max_batch]
  local engine="$1" ckpt="$2" c="$3" dir="$4" mb="${5:-}"
  if [ "$engine" = torch ]; then
    uv run drawing-serve-bench --engine torch --checkpoint "$ckpt" --benchmark "$bench" \
      --concurrency "$c" ${mb:+--max-batch "$mb"} --output "$dir"
  else
    local srv="$servers/$(basename "$ckpt")-c$c-$(date +%s)"
    scripts/p1_3_serve.sh "$ckpt" "$c" "$srv" || return 1
    local rc=0
    uv run drawing-serve-bench --engine vllm --checkpoint "$ckpt" --benchmark "$bench" \
      --concurrency "$c" --server-info "$srv/server.json" --output "$dir" || rc=$?
    cp "$srv/server.json" "$srv/server.log" "$dir/" 2>/dev/null || true
    stop_server "$srv"
    return $rc
  fi
}

run() { # name engine ckpt C [max_batch]
  local name="$1" engine="$2" ckpt="$3" c="$4" mb="${5:-}"
  local dir="$out/$name/$model/c$c"
  [ -f "$dir/metrics.json" ] && { say "skip $name c$c (done)"; return 0; }
  for try in 1 2; do
    gpu_idle
    [ -e "$dir" ] && mv "$dir" "$dir.failed-$(date +%s)"
    mkdir -p "$(dirname "$dir")"
    say "start $name c$c try $try ${mb:+max_batch $mb}"
    if attempt "$engine" "$ckpt" "$c" "$dir" "$mb" >> "$log" 2>&1; then
      score "$dir"
      say "done $name c$c: $(python3 -c "import json,sys;s=json.load(open(sys.argv[1]))['summary'];print(s['documents_per_second'],'docs/s, peak',s['peak_vram_mib'],'MiB')" "$dir/run.json")"
      return 0
    fi
    say "fail $name c$c try $try"
    # PyTorch: a mid-run OOM is retried one batch smaller (brief, autonomy)
    if [ "$engine" = torch ] && [ -n "$mb" ] && grep -q "out of memory" "$log"; then mb=$((mb - 1)); fi
  done
  say "giving up on $name c$c"; return 1
}

parity() {
  local dir="$out/parity/$model"
  mkdir -p "$dir"
  [ -f "$dir/e0.json" ] || { gpu_idle; say "parity e0"; uv run drawing-parity --engine torch \
    --checkpoint "$bf16" --benchmark "$bench" --output "$dir/e0.json" >> "$log" 2>&1; }
  local pairs=("e1:$bf16" "e2:$w4")
  [ "$variant" = official ] && pairs=("e2-official:$w4-official")
  for pair in "${pairs[@]}"; do
    local name="${pair%%:*}" ckpt="${pair#*:}"
    if [ ! -f "$dir/$name.json" ]; then
      gpu_idle; say "parity $name"
      local srv="$servers/parity-$name-$model-$(date +%s)"
      scripts/p1_3_serve.sh "$ckpt" 1 "$srv" >> "$log" 2>&1
      uv run drawing-parity --engine vllm --benchmark "$bench" --output "$dir/$name.json" \
        >> "$log" 2>&1 || { stop_server "$srv"; return 1; }
      stop_server "$srv"
    fi
    [ -f "$dir/$name-vs-e0.json" ] || uv run drawing-parity --engine compare \
      --reference "$dir/e0.json" --other "$dir/$name.json" --output "$dir/$name-vs-e0.json" \
      | tee -a "$log"
  done
}

say "begin model $model ${variant}"
status=0
if [ "$variant" = official ]; then
  for c in 1 32; do run e2-vllm-w4a16-official vllm "$w4-official" "$c" || status=1; done
  parity || status=1
  say "end model $model official status $status"
  exit $status
fi
for c in 1 8 32; do run e1-vllm-bf16 vllm "$bf16" "$c" || status=1; done
for c in 1 8 32; do run e2-vllm-w4a16 vllm "$w4" "$c" || status=1; done
run e0-torch-bf16 torch "$bf16" 1 || status=1
# Largest batch that fits (measured per model: 19 for the 2B; set for the 4B).
run e0-torch-bf16 torch "$bf16" 8 "${E0_MAX_BATCH_8:-8}" || status=1
run e0-torch-bf16 torch "$bf16" 32 "${E0_MAX_BATCH_32:-19}" || status=1
parity || status=1
say "end model $model status $status"
exit $status
