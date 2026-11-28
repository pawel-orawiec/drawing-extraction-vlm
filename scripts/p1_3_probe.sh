#!/usr/bin/env bash
# P1.3 vLLM probe: serve a checkpoint, send N dev sheets, compare with PyTorch.
# Usage: scripts/p1_3_probe.sh CKPT_DIR N OUT.json
set -euo pipefail
ckpt="$1"; n="$2"; out="$3"
vllm=/data/drawing-extraction-vlm/envs/vllm/bin/vllm
port=8013
# FlashInfer sampling kernels JIT-compile and need nvcc (not installed); greedy
# decoding does not depend on the sampler, so use vLLM's PyTorch sampler.
export VLLM_USE_FLASHINFER_SAMPLER=0
"$vllm" serve "$ckpt" --served-model-name student --port "$port" \
  --dtype bfloat16 --max-model-len 9728 --max-num-seqs 1 \
  --no-enable-prefix-caching --gpu-memory-utilization 0.5 \
  --limit-mm-per-prompt '{"image": 1}' > "${out%.json}.server.log" 2>&1 &
pid=$!
trap 'kill $pid 2>/dev/null; wait $pid 2>/dev/null || true' EXIT
for _ in $(seq 600); do
  curl -sf "http://127.0.0.1:$port/health" >/dev/null && break
  kill -0 $pid 2>/dev/null || { echo "server died"; tail -30 "${out%.json}.server.log"; exit 1; }
  sleep 1
done
uv run python scripts/p1_3_probe.py "http://127.0.0.1:$port" student "$n" "$out"
