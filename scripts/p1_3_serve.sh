#!/usr/bin/env bash
# Start a vLLM server for one P1.3 configuration and wait until it is ready.
# Usage: scripts/p1_3_serve.sh CKPT_DIR CONCURRENCY OUT_DIR
# Writes OUT_DIR/server.json (flags, env, pid, KV budget) and OUT_DIR/server.log.
# KV cache = what CONCURRENCY sequences of MAX_LEN need (spec P1.3, "VRAM");
# fails if vLLM reports room for fewer. Stop with: kill "$(jq .pid OUT_DIR/server.json)".
set -euo pipefail
ckpt="$1"; c="$2"; out="$3"
max_len=9728
port="${P13_PORT:-8013}"
vllm=/data/drawing-extraction-vlm/envs/vllm/bin/vllm
mkdir -p "$out"
kv=$(uv run python -m drawing_extraction.engine.kv_budget "$ckpt/config.json" "$max_len" "$c")
# FlashInfer sampling kernels JIT-compile and need nvcc (not installed); greedy
# decoding does not depend on the sampler, so use vLLM's PyTorch sampler.
export VLLM_USE_FLASHINFER_SAMPLER=0
args=(serve "$ckpt" --served-model-name student --port "$port"
  --dtype bfloat16 --max-model-len "$max_len" --max-num-seqs "$c"
  --no-enable-prefix-caching --kv-cache-memory-bytes "$kv"
  --limit-mm-per-prompt '{"image": 1}')
setsid "$vllm" "${args[@]}" > "$out/server.log" 2>&1 &
pid=$!
for _ in $(seq 900); do
  curl -sf "http://127.0.0.1:$port/health" >/dev/null && break
  kill -0 "$pid" 2>/dev/null || { echo "server died"; tail -20 "$out/server.log"; exit 1; }
  sleep 1
done
curl -sf "http://127.0.0.1:$port/health" >/dev/null || { echo "server not ready"; kill "$pid"; exit 1; }
room=$(grep -oP 'Maximum concurrency for [0-9,]+ tokens per request: \K[0-9.]+' "$out/server.log" | tail -1)
if ! awk -v r="$room" -v c="$c" 'BEGIN { exit !(r >= c) }'; then
  echo "vLLM has room for $room sequences, need $c"; kill "$pid"; exit 1
fi
version=$(curl -sf "http://127.0.0.1:$port/version")
python3 - "$out/server.json" "${args[@]}" <<PY
import json, sys
json.dump({
    "pid": $pid, "port": $port, "checkpoint": "$ckpt", "max_num_seqs": $c,
    "max_model_len": $max_len, "kv_cache_memory_bytes": $kv,
    "vllm_reported_max_concurrency": float("$room"), "version": $version,
    "env": {"VLLM_USE_FLASHINFER_SAMPLER": "0"},
    "argv": ["vllm"] + sys.argv[2:],
}, open(sys.argv[1], "w"), indent=1)
PY
echo "ready: pid $pid, room for $room sequences"
