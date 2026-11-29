#!/usr/bin/env bash
# P2.2a gate point 3 (spec docs/specs/p2-2-gpu-kernels.md, part A, method 6):
# Nsight Compute DRAM bytes of the GPU side of one batch of 8 dev sheets,
# reference (H2D of the served uint8 pixel_values + vLLM input norm) vs ours
# (H2D of the 8-bit image + the fused kernel). Needs the GPU performance
# counters (driver setting NVreg_RestrictProfilingToAdminUsers=0); without
# them ncu fails with ERR_NVGPUCTRPERM and nothing is written to artifacts.
# Usage: scripts/p2_2a_ncu.sh [OUT_DIR]   (default artifacts/p2.2/prep/ncu)
set -euo pipefail
out="${1:-artifacts/p2.2/prep/ncu}"
ref="/data/drawing-extraction-vlm/p2.2/prep-ref"
py=/data/drawing-extraction-vlm/envs/vllm/bin/python
ncu=/usr/local/cuda-13.0/bin/ncu
if [ -e "$out" ]; then echo "error: $out exists; results are never overwritten" >&2; exit 2; fi
if grep -q "RmProfilingAdminOnly: 1" /proc/driver/nvidia/params; then
  echo "error: GPU counters are admin-only (RmProfilingAdminOnly: 1); see the P2.2a report" >&2
  exit 3
fi
tmp="$(mktemp -d build/p2.2/ncu.XXXXXX)"
export PYTHONPATH=src VLLM_USE_FLASHINFER_SAMPLER=0
for mode in reference ours; do
  "$ncu" --csv --target-processes all \
    --kernel-name "regex:_fused_mm_input_norm_kernel|_prep_kernel" \
    --metrics dram__bytes_read.sum,dram__bytes_write.sum \
    --log-file "$tmp/$mode.csv" \
    "$py" scripts/p2_2a_ncu_workload.py "$mode" "$ref" "$tmp/$mode-bytes.json"
done
"$py" scripts/p2_2a_ncu_summary.py "$tmp" "$out" "$0 $*"
