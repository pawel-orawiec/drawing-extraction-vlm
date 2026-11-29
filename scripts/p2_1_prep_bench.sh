#!/usr/bin/env bash
# P2.1 offline stage benchmark (spec docs/specs/p2-1-nsys-audit.md, Method 3).
# Usage: scripts/p2_1_prep_bench.sh vllm|gpu|torch CKPT OUT [drawing-prep-bench options]
#   vllm: the vLLM 0.33.0 env's Python with this repo's src on the path (as served);
#   gpu: the P2.2a fused kernel path (spec P2.2 part A), same env as vllm;
#   torch: the project env (E0's transformers), like drawing-serve-bench --engine torch.
# OMP_NUM_THREADS is left as the server had it (unset), so vLLM's processor
# thread setting is the served one.
set -euo pipefail
engine="$1"; ckpt="$2"; out="$3"; shift 3
args=(--engine "$engine" --checkpoint "$ckpt" --benchmark build/benchmarks/p1.0-dev --output "$out" "$@")
if [ "$engine" = vllm ] || [ "$engine" = gpu ]; then
  export VLLM_USE_FLASHINFER_SAMPLER=0
  PYTHONPATH=src /data/drawing-extraction-vlm/envs/vllm/bin/python -c \
    'import sys; from drawing_extraction.cli import prep_bench_main; sys.exit(prep_bench_main(sys.argv[1:]))' \
    "${args[@]}"
else
  UV_NO_SYNC=1 uv run drawing-prep-bench "${args[@]}"
fi
