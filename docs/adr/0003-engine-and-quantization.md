# ADR 0003 — Engine and quantization: vLLM, W4A16 GPTQ (Marlin)

**Status:** proposed 2026-11-28, accepted together with
[`p1-3-engine-quant.md`](../specs/p1-3-engine-quant.md)
**Context:** roadmap gate `P1.3`; models in [ADR 0002](0002-model-family.md).

## Context

`P1.3` compares PyTorch BF16 with an optimized engine in BF16 and INT4
W4A16 on the RTX 3090 (Ampere SM 8.6, no native FP8). The student is the
merged Qwen3.5-2B, a hybrid model (Gated DeltaNet + full attention) with a
vision tower. The roadmap names vLLM or TensorRT-LLM.

## Decision

- **Engine: vLLM**, served through its OpenAI-compatible server, version
  pinned in `envs/vllm/` (the newest release that is at least two weeks old
  and passes the P1.3 probe). vLLM docs list `Qwen3_5ForConditionalGeneration`
  from 0.19 to 0.26.
- **No TensorRT-LLM.** Its Qwen3.5 guides cover the MoE models on
  Hopper/Blackwell only, and no dense Ampere path was found (ADR 0002
  support check).
- **Quantization: W4A16, GPTQ via llm-compressor**, symmetric, group 128,
  `compressed-tensors` format, Marlin kernels in vLLM. Vision tower,
  embedding / `lm_head` and Gated DeltaNet projections stay BF16, as in the
  official llm-compressor Qwen3.x recipes. AWQ is the fallback if GPTQ
  misses the accuracy criterion on `dev`.

## Consequences

- Separate uv environments for vLLM and llm-compressor (own torch
  versions); the main package's lock and the frozen benchmark stay as
  they are.
- Only part of the 2B's weights shrink (≈ 1.3 B of ≈ 2.1 B), so its memory
  saving is limited (see the spec's expectation).
- An engine or quantization change later is a new ADR and new runs, never
  a swap inside existing results.

Sources: docs.vllm.ai (`vllm.model_executor.models.qwen3_5`, v0.19–v0.26);
docs.vllm.ai/projects/llm-compressor (Qwen3.8 27B W4A16 example, Qwen3.5
NVFP4 VL example); model cards `confamnode/Qwen3.5-9B-quantized.w4a16`,
`LostGentoo/Qwen3.5-4B-AWQ`.
