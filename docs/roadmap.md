# Roadmap — drawing-extraction-vlm

## Problem

Extract structured engineering data — dimensions, tolerances and fits (e.g.
`H7/g6`, `±0.02`), GD&T, materials, title-block fields and BOM tables — from
dense 2D technical drawings (PDF/PNG) on a single local GPU, without sending
confidential drawings to a cloud API and at a fraction of the cost of a
frontier API.

## Target hardware

NVIDIA GeForce RTX 3090, 24 GB, Ampere SM 8.6 (`rtx3090_server`). BF16, FP16,
INT8 and W4A16 (Marlin) are in scope; FP8 is not available natively.

## Gates

### P1.0 — Deterministic evaluation benchmark

At least 500 challenging sheets: openly licensed drawings, synthetic sheets with
controlled noise, and original CAD-generated drawings. An automated evaluator
reports JSON schema validity (target 100%), exact match for tolerances and fits,
and false-positive rate on fields absent from the drawing.

### P1.1 — Baseline and visual-token budget

Teacher (large model) versus raw open-weights student (3B/7B class) in plain
PyTorch BF16, plus quality as a function of input resolution / number of
visual tokens.

### P1.2 — Fine-tuning and distillation

A trained adapter improving F1 on critical fields by at least +20 percentage
points over the raw student and reaching within 3% of the teacher.

### P1.3 — Inference engine and quantization

PyTorch BF16 vs vLLM BF16 vs vLLM / TensorRT-LLM INT4 W4A16 (Marlin) at 1, 8
and 32 concurrent requests. Criterion: at least 3.5× throughput (documents/s)
and at least 45% lower VRAM, with extraction-accuracy degradation below 1.0%
relative to BF16.

### P1.4 — Publication

Public repository, weights on Hugging Face, and a unit-economics calculator
(local GPU cost per 100,000 pages vs frontier-API cost).

### P2.1 — Nsight Systems bottleneck audit

`.nsys-rep` trace of the complete pipeline; GPU idle gaps caused by image
decoding, dynamic tiling and host-to-device transfer identified and documented.

### P2.2 — GPU kernels: image preparation and vision-encoder attention

Amended 2026-11-29 after the `P2.1` audit (owner decision; spec
`docs/specs/p2-2-gpu-kernels.md`). The audit showed image preparation is
≈ 3 % of a request and the vision encoder 59 % of GPU time at 32
concurrent requests, so `P2.2` has two parts.

**P2.2a — Fused GPU image preparation.** A custom OpenAI Triton kernel
fusing resize/pad, dynamic patch slicing, normalization and the cast in one
pass, with PNG decode on the CPU in parallel threads (the sheets are PNG,
which nvJPEG does not decode). Criterion: agreement with the CPU/PyTorch
reference (`atol=1e-3`), reduced global memory traffic shown in Nsight
Compute, and a 3–5× reduction in image batch preparation time (baseline
fixed in `P2.1`).

**P2.2b — Low-precision vision-encoder attention.** A custom Triton
attention kernel for the vision encoder (INT8 `Q·Kᵀ`, FP16 `P·V`) served in
vLLM. Criterion: encoder attention at least 1.5× faster than the served
FlashAttention-2, critical-field F1 degradation below 1.0 % on the full
benchmark, and the end-to-end effect at 1 and 32 concurrent requests
reported.
