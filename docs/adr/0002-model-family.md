# ADR 0002 — Model family: Qwen3.5 students, Qwen3.8 teacher

**Status:** accepted for `P1.1`, 2026-11-20 (owner decision)
**Context spec:** [`p1-1-baseline.md`](../specs/p1-1-baseline.md), section "Models"

## Context

`P1.1` compares a large teacher with a raw open-weights student; `P1.2`
fine-tunes the student; `P1.3` compares the student in BF16 with W4A16 on an
RTX 3090 (24 GB, Ampere, no native FP8). The student must therefore run in
plain PyTorch BF16 on 24 GB and be fine-tunable there. Weights published at
`P1.4` must carry a license that allows redistribution of derived weights.

Open-weight families checked on 2026-11-20: Qwen3.8 (Aug 2026) and Qwen3.6
(Apr 2026) publish open weights only at 27B and above (≈ 54 GB in BF16);
Qwen3.5 (Feb 2026) has natively multimodal 0.8B–9B models; Qwen3-VL (2025)
is older. The owner asked for the newest models.

## Decision

- **Students:** `Qwen/Qwen3.5-9B` at revision
  `c202236235762e1c871ad0ccb60c8ee5ba337b9a` and `Qwen/Qwen3.5-4B` at
  `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`; model cards at those revisions
  state `license: apache-2.0`, `pipeline_tag: image-text-to-text`.
  `P1.2` picks one of them by `dev` results, fine-tuning memory and engine
  support.
  2026-11-21 (owner): `P1.2` fine-tunes the 4B; the raw 9B already scores
  0.895 `dev` critical F1, which leaves no room for the gate's +20 pp
  (see [`p1-2-finetune.md`](../specs/p1-2-finetune.md)).
- **Teacher:** Qwen3.8-27B, quantized Q4_K_M, run locally through ollama
  (`qwen3.8:27b`, digest `aaee06c39dcf2437cde036998d960e1fc1494b8191be7cc9657d01e509097813`,
  license file: Apache License 2.0). Fallback: `qwen3.6:27b` (digest
  `a50eda8ed977…`, Apache License 2.0). Its scores are reported as "teacher
  at Q4", not as the BF16 model.

## Consequences

- No cloud API: no data leaves the workstation, no API cost, and teacher
  outputs may later serve as training data under Apache-2.0 (re-checked
  before `P1.2` uses them).
- Qwen3.5 uses hybrid linear attention (Gated DeltaNet + full attention).
  Support in the fine-tuning stack and in vLLM / TensorRT-LLM W4A16 must be
  verified before `P1.2` / `P1.3` commit to it; if missing, this ADR is
  revisited rather than the gate silently changed.
- The 9B student in BF16 (19.3 GB) leaves ≈ 4 GB for activations; very high
  resolutions may not fit and are then reported as "does not fit".
- A newer family later means a new ADR and new baseline runs, never a
  swap inside existing results.

## Support check (2026-11-21, desk research, not yet run here)

Recorded so `P1.2` / `P1.3` specs start from it; each point is re-verified by
an actual run before a gate depends on it.

- **Fine-tuning.** Unsloth documents Qwen3.5 vision, text and RL fine-tuning
  and ships a Qwen3.5-4B vision notebook. Its guide advises **against
  QLoRA (4-bit) training** for Qwen3.5 because of larger-than-usual
  quantization error, i.e. 16-bit LoRA. On 24 GB this is easy for the 4B
  (9.3 GB weights) and tight for the 9B (19.3 GB weights before activations
  at ≈ 4.5k visual tokens); a memory probe decides. Text-only QLoRA of
  `unsloth/Qwen3.5-9B` already runs on this workstation in another project
  (unsloth 2026.6.2, transformers 5.5.0).
- **W4A16 serving.** vLLM loads community Qwen3.5 W4A16 checkpoints in the
  `compressed-tensors` format (llm-compressor, Marlin kernels), usually with
  the vision tower and the Gated DeltaNet layers kept in BF16. An AWQ export
  from another tool was reported to crash vLLM on DeltaNet projection shapes
  not divisible by the group size.
- **TensorRT-LLM.** Official Qwen3.5 guides cover the MoE models on
  Hopper/Blackwell; nothing found for dense 4B/9B on Ampere. `P1.3` should
  therefore plan on vLLM for the RTX 3090.
- **Linear-attention kernels.** The `P1.1` runs used transformers' PyTorch
  fallback for the Gated DeltaNet layers (`flash-linear-attention` and
  `causal-conv1d` not installed); run metadata records this from harness
  0.1.0 onwards. Wall times from these runs are not representative of an
  optimized engine.

Sources: unsloth.ai/docs (Qwen3.5 fine-tune guide); huggingface.co model
cards `LostGentoo/Qwen3.5-4B-AWQ`, `confamnode/Qwen3.5-9B-quantized.w4a16`;
github.com/intel/auto-round/issues/1496; nvidia.github.io/TensorRT-LLM
deployment guides for Qwen3.5.
