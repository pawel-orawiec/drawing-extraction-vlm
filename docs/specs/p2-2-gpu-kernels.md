# Spec P2.2 — GPU kernels: image preparation, then the vision encoder

**Status:** accepted 2026-11-29 (owner, Q1–Q4 answered as proposed).
Unattended GPU runs still need an approved Plan Brief.
**Parent:** [`docs/roadmap.md`](../roadmap.md) gate `P2.2`, amended as
proposed below. Measurements and baseline from
[`p2-1-nsys-audit.md`](p2-1-nsys-audit.md) (Results; owner decision
2026-11-29: "do both"). Served configuration as frozen in
[`p1-3-engine-quant.md`](p1-3-engine-quant.md).

## Problem

The roadmap's `P2.2`, unchanged so far:

> GPU decode (nvJPEG / torchvision GPU) plus a custom OpenAI Triton kernel
> fusing resize/pad, dynamic patch slicing, normalization and FP16 cast in
> one pass. Criterion: agreement with the CPU/PyTorch reference
> (`atol=1e-3`), reduced global memory traffic shown in Nsight Compute,
> and a 3–5× reduction in image batch preparation time.

`P2.1` measured that this image preparation is ≈ 90 ms of a 2.87 s
request at C = 1 and does not limit C = 32 throughput: the GPU is busy
99.7 %, and 59 % of its time is the vision encoder (0.628 s per sheet).
The owner decided to do both: part A is the preparation kernel as
written; part B targets the vision encoder.

## What the `P2.1` data says about each part

**Part A, preparation (baseline: S1 + S2 + S3 for 8 sheets, 621.9 ms
p50, `artifacts/p2.1/prep-bench/vllm-b8`):**

| Stage, B = 8 | p50 ms | Where it runs today |
|---|---|---|
| S1 PNG decode | 217.2 | CPU, Pillow, one thread |
| S2 tiling (`Qwen2VLImageProcessorFast`) | 370.6 | CPU, torch ops |
| S3 IPC encode + host-to-device | 1.4 + 32.7 | CPU, then PCIe |

- The benchmark sheets are **PNG**. nvJPEG and `torchvision.io.decode_jpeg`
  decode JPEG only; `torchvision.io.decode_png` runs on the CPU. If S1
  stays as it is, the best reachable reduction is 621.9 / 217.2 ≈ 2.9×,
  even with S2 + S3 at zero, which is **below the 3× minimum**. The
  decode is therefore a decision (Q1), not a detail.
- S2 + S3 move to the GPU naturally: upload the decoded 8-bit grayscale
  image (≈ 4.7 MB per sheet) instead of the prepared tensor, and let one
  Triton kernel do resize, normalize, patch layout and cast. That also
  cuts the host-to-device bytes (the roadmap's memory-traffic criterion
  is measured on the GPU side with Nsight Compute).

**Part B, vision encoder (trace A, 10 encoder calls, kernel time):**

| Kernel group | ms per sheet | share |
|---|---|---|
| `flash_fwd_kernel` (FlashAttention-2 forward, 24 layers) | 445.7 | 71.2 % |
| GEMMs (QKV, projection, MLP) | ≈ 150 | ≈ 24 % |
| element-wise, rotary, layer norm | ≈ 31 | ≈ 5 % |
| total | 626.4 | |

- Each image is 18,240 patches of 16 px (2560 × 1824 after rounding to
  32 px); every layer runs **full attention** over all of them (hidden
  1024, 16 heads of 64). That is ≈ 4 · n² · d = 1.36 TFLOP per layer,
  32.7 TFLOP per sheet, done at ≈ 73 TFLOP/s. **Estimate, to be checked
  with Nsight Compute in the probe:** this is about the RTX 3090's BF16
  tensor-core rate with FP32 accumulation (≈ 71 TFLOP/s dense at the rated
  boost clock). A faster BF16 attention kernel has little room left.
- Batching several images per encoder call does not reduce work: one
  image already fills the GPU (C = 32 shows the same 0.628 s per call as
  C = 1).
- What does change the cost on Ampere is **cheaper arithmetic**: INT8
  tensor-core throughput is 4× that of BF16 with FP32 accumulation, and
  FP16 with FP16 accumulation 2×. Quantizing Q and K to INT8 for
  `Q·Kᵀ` (with K smoothed) and computing `P·V` in FP16 is the
  SageAttention approach (Zhang et al., 2024; its first version is
  written in Triton). Its published speedups are on other GPUs; on this
  3090 it is a hypothesis to measure in the probe. FP8 variants
  (SageAttention 2 and later) need Ada or Hopper and are **out of
  scope**: the 3090 has no FP8 tensor cores.
- Upper bound, if attention became 2× faster and nothing else changed:
  ≈ 223 ms saved per sheet, the GPU time per sheet at C = 32 from ≈ 1.06 s
  to ≈ 0.84 s, i.e. throughput ≈ +27 %. Arithmetic, not a measurement.

## Roadmap amendment (Q4, accepted 2026-11-29)

The `P2.2` section of the roadmap is replaced by two parts:

> **P2.2a — Fused GPU image preparation.** A custom OpenAI Triton kernel
> fusing resize/pad, dynamic patch slicing, normalization and the cast in
> one pass, with PNG decode as decided in the spec (multi-threaded CPU
> decode; the sheets are PNG, which nvJPEG does not decode). Criterion: agreement
> with the CPU/PyTorch reference (`atol=1e-3`), reduced global memory
> traffic shown in Nsight Compute, and a 3–5× reduction in image batch
> preparation time (baseline fixed in `P2.1`).
>
> **P2.2b — Low-precision vision-encoder attention.** A custom Triton
> attention kernel for the vision encoder (INT8 `Q·Kᵀ`, FP16 `P·V`) served
> in vLLM. Criterion: encoder attention at least 1.5× faster than the
> served FlashAttention-2, critical-field F1 degradation below 1.0 % on
> the full benchmark, and the end-to-end C = 1 / C = 32 effect reported.

## Part A — method

1. **Reference.** The served path, bit-for-bit: `drawing-prep-bench`'s
   vLLM backend (`HfRenderer`, `Qwen2VLImageProcessorFast`, vLLM 0.33.0,
   transformers 5.20.2). The reference output is `pixel_values` and
   `image_grid_thw` per sheet; the prompt-token count must stay 5552.
2. **Kernel.** Input: decoded 8-bit grayscale pixels on the GPU, one
   tensor per sheet. One Triton kernel (or a small fixed sequence, if one
   pass is not possible; logged) produces `pixel_values` in the dtype the
   encoder consumes. The resize must match the reference's interpolation;
   a mismatch is a parity failure, not a tolerance to widen.
3. **Decode (Q1: CPU, many threads).** PNG decode stays on the CPU,
   one sheet per worker thread (Pillow releases the GIL while decoding),
   with the thread count recorded in the run header; the decoded 8-bit
   pixels are copied to the GPU, and everything after that runs on the
   GPU. The decode is part of the measured S1 + S2 + S3, as in the
   baseline.
4. **Timing.** A new `drawing-prep-bench` backend, same harness and rule
   1 (20 warmup, ≥ 200 timed, synchronized, p50 / p95 / p99), B = 8 and
   B = 32, same sheets and order as the baseline.
5. **Parity.** On all 200 `dev` sheets: max absolute error of
   `pixel_values` against the reference (`atol=1e-3`, as the roadmap
   says), and equal `image_grid_thw`. The task metric is not needed for
   part A if parity holds at `atol=1e-3`; if the kernel is also served
   (not required), rule 2 applies in full.
6. **Memory traffic.** Nsight Compute on the GPU kernels of both paths for
   one batch of 8: DRAM bytes read + written, reported side by side.
   The CPU path's GPU side is the host-to-device copy plus anything the
   encoder's input layer re-reads.

## Part B — method

1. **Probe (no new kernel).** Nsight Compute on one encoder call of the
   served model: the attention kernel's tensor-pipe utilization and
   achieved FLOP/s, to confirm or correct the estimate above. Then an
   existing INT8 attention implementation, if one installs without system
   changes (Q2), timed on the encoder's real shapes. This bounds what a
   kernel can reach before one is written.
2. **Kernel.** Triton, forward only, non-causal, variable length (one
   image = one sequence), head dim 64, 16 heads. Q and K per-block INT8
   with K mean-smoothing; P and V in FP16 with FP16 accumulation for
   `P·V`; output BF16.
3. **Unit parity.** On the encoder's real activations (captured Q, K, V
   from 20 `dev` sheets): max absolute error and cosine similarity of the
   attention output against FlashAttention-2 in BF16, per layer; and of
   the encoder output (the vision embeddings) against the served encoder.
4. **Serving.** The kernel replaces the vision attention through a vLLM
   plugin (Q3); vLLM itself stays 0.33.0 and unpatched. Everything else
   as frozen in P1.3.
5. **Task metric (rule 2, rule 3 spirit).** The P1.3 `dev` runs repeated
   with the kernel: E2 at C = 1 and C = 32, scored with the same
   evaluator; critical-field F1 change against the E2 runs in
   `artifacts/p1.3/`. Then once on `test`, after `P1.0` acceptance, with
   no tuning on `test`.
6. **Timing.** Encoder attention kernel time per sheet (Nsight Systems,
   the `P2.1` analysis, kernel time in `execute_mm_encoder`), and the
   end-to-end documents/s at C = 1 and 32 against P1.3's E2.

## The gate, made checkable

**P2.2a** passes when, on `dev`:

1. `pixel_values` max absolute error ≤ 1e-3 on all 200 sheets, grid equal.
2. Image batch preparation (S1 + S2 + S3 as defined in `P2.1`) for B = 8
   is at most 621.9 / 3 = 207.3 ms p50 (rule-1 counts); B = 32 reported.
3. Nsight Compute DRAM traffic of the GPU path is lower than the
   reference's GPU side for the same batch, with numbers.

**P2.2b** passes when, on `dev` (then `test` for the accuracy part):

1. Unit parity reported per layer (max absolute error, cosine); no
   threshold of its own, the task metric decides.
2. Encoder attention kernel time per sheet at least 1.5× lower than the
   served FlashAttention-2 (445.7 ms in `P2.1`; re-measured in the same
   session).
3. Critical-field F1 degradation below 1.0 % relative to E2 at C = 1 and
   C = 32.
4. End-to-end documents/s at C = 1 and 32 reported against P1.3 (no
   threshold: it shows what the kernel is worth).

## Failure behaviour

- Part A parity fails because of interpolation details → fix the kernel;
  never widen `atol`. If exact agreement with the reference's resize is
  impossible in one pass, a two-pass kernel is allowed (logged).
- Part A reaches parity but not 3× → reported as missed with the stage
  times; the target is not changed silently.
- Part B probe shows INT8 attention on this GPU is not faster than
  FlashAttention-2 → reported, and part B stops there for the owner to
  decide; no kernel is written against a disproved premise.
- Part B F1 drops by 1 % or more → reported; finer quantization (smaller
  blocks, per-token scales) may be tried on `dev` only, each try logged.
  Never tuned on `test`.

## Acceptance

- [x] Spec and roadmap amendment accepted by the owner (Q1–Q4).
- [x] Part A: kernel, parity test, prep-bench backend, Nsight Compute
      comparison; the three gate points reported. (2026-11-30: all three
      met on `dev`.)
- [x] Part B: probe; kernel with unit parity tests; vLLM plugin;
      `dev` runs scored; the four gate points reported; `test` after
      `P1.0`. (2026-11-29: all done on `dev`, four gate points met;
      2026-12-05: accuracy on `test` met at C = 1 and 32, decision log.)
- [ ] `docs/journey.md` chapter per part; Milestone Report per part.
- [ ] `ruff`, `mypy --strict`, `pytest` pass; GPU tests marked and run on
      the 3090.

## Results — P2.2a on `dev` (2026-11-29)

All three gate points are met on `dev` (gate point 3 on 2026-11-30, after
the owner enabled the driver's GPU-counter setting). Platform
`rtx3090_server`; vLLM 0.33.0 environment; kernel in
`src/drawing_extraction/kernels/image_prep.py`, bench backend `GpuPrep`.

| Gate point | Result | Evidence |
|---|---|---|
| 1. Parity, 200 sheets, `atol=1e-3` | **met**: bit-identical; max abs 0 and 0 differing elements in all three outputs (uint8 = the served `pixel_values`; BF16 and FP32 = vLLM's input norm applied to them); grid 200/200, prompt tokens 200/200 (5552) | `artifacts/p2.2/prep/parity.json` |
| 2. B = 8, S1 + S2 + S3 p50 ≤ 207.3 ms | **met**: 80.8 ms (p95 85.5, p99 92.0), 7.7× under P2.1's 621.9 ms; same-session reference 613.1 ms (7.6×). B = 32: 235.8 ms vs 2478.1 ms (10.5×) | `artifacts/p2.2/prep/summary.md`, `gpu-b8/`, `vllm-b8/` |
| 3. DRAM traffic (ncu), 8 sheets | **met**: GPU side 500.5 MB (ours) vs 875.2 MB (reference), 1.75× lower. Kernels measured by `ncu` (`dram__bytes_read/write.sum`): ours read 38.6 / write 424.8 MB, vLLM input norm read 225.7 / write 425.4 MB; H2D counted from tensor sizes 37.1 vs 224.1 MB | `artifacts/p2.2/prep/ncu/` (raw CSV + summary) |

- Where the 80.8 ms goes (B = 8, p50): PNG decode on 8 threads 64.8 ms
  (one thread: 216 ms), kernel launches + prompt tokens 11.8 ms, copy of
  the 8-bit images 3.9 ms, hand-off 0.2 ms. The kernel alone takes
  0.113 ms per sheet in BF16 (0.083 ms uint8), less than vLLM's own input
  norm on the served tensor (0.124 ms), which the fused BF16 output makes
  unnecessary.
- uint8 and BF16 output time the same at B = 8 and 32; decode limits both.
- Not served: the kernel is measured in the prep bench only (the spec does
  not require serving; P2.1 showed preparation is ≈ 3 % of a request).

## Results — P2.2b on `dev` (2026-11-29)

All four gate points are met on `dev`; the accuracy part waits for `test`
after `P1.0` acceptance. Platform `rtx3090_server`; E2 = vLLM 0.33.0,
merged 2B W4A16, everything as frozen in P1.3; the kernel served through
the plugin with `DX_VIT_ATTN=int8`.

| Gate point | Result | Evidence |
|---|---|---|
| 1. Unit parity per layer | reported: 48 captured layers, mean abs error 1.06e-3 vs exact FP32 (FA2 2.9e-4), worst-token cosine 0.99897; vision embeddings vs an FP32 encoder: mean cosine 0.9831 / 0.9901 (BF16 as served: 0.9837 / 0.9913) | `artifacts/p2.2/kernel/layers.json`, `embeddings.json` |
| 2. Attention ≥ 1.5× faster, same session | **met**: 445.9 → 227.3 ms per sheet (1.96×); with quantization and V conversion ≈ 235.5 ms (≈ 1.89×) | `artifacts/p2.2/kernel/encoder-c1-same-session.json` |
| 3. Critical F1 loss < 1.0 % at C = 1, 32 | **met**: 0.9880 → 0.9880 at both (± 0.00 %) | `artifacts/p2.2/kernel/summary/summary.md` |
| 4. docs/s vs P1.3 E2 | C = 1: 0.344 → 0.372 (+8.1 %); C = 32: 0.853 → 1.054 (+23.5 %) | same |

- Whole encoder kernel time per sheet 626.7 → 424.5 ms (1.48×); GEMMs
  are untouched (148.9 → 157.1 ms; the card is power-limited, clocks vary).
- Answers byte-equal to P1.3: 197/200 at C = 1, 199/200 at C = 32. The
  differences: one BOM part number left empty, one dimension read as 105
  instead of 10, one extra chamfer. Other metrics: C = 32 all identical;
  C = 1 dimensions F1 0.9879 → 0.9876, BOM F1 0.9739 → 0.9797.
- The plugin alone (FlashAttention inherited) gives 200/200 answers equal
  to P1.3 (`artifacts/p2.2/kernel/fa-c1`).

## Risks

- **Resize parity.** The reference resizes with torchvision's
  antialiased **bicubic** interpolation (`Qwen2VLImageProcessor.resample`
  = BICUBIC, `antialias=True`, transformers 5.20.2), here a small
  vertical change (1810 → 1824 rows, width 2560 unchanged); matching it at
  `atol=1e-3` in a fused kernel needs the same filter weights. Mitigation: unit tests on
  synthetic images with known output before real sheets.
- **INT8 attention accuracy on drawings.** Thin lines and small text are
  exactly what attention quantization could blur. The task metric over
  the full benchmark is the only judge.
- **vLLM plugin surface.** The vision attention call in vLLM 0.33.0 may
  not be replaceable by a plugin without touching private code.
  Mitigation: the probe checks this first; if it needs a patch to vLLM, it
  is a question for the owner.
- **Nsight Compute permissions.** GPU performance counters may need
  admin rights (`sudo` or the driver's profiling setting). That is a
  system change: the owner's decision, asked when it happens.

## Out of scope

- FP8 anything (no FP8 tensor cores on the RTX 3090).
- Changing the image resolution, the vision architecture (for example
  windowed attention) or retraining: those change the model, not the
  kernel.
- Quantizing the vision MLP (≈ 24 % of the encoder); possible later work.
- The `test` split for development.

## Owner decisions

- **Q1, PNG decode in part A.** (a) **CPU decode in parallel threads**,
  everything after it on the GPU; simple and honest, but the roadmap's
  "GPU decode" clause is replaced by "PNG decode as decided"
  (recommended: the 3× target becomes reachable, and nothing is
  installed). (b) GPU decode: inflate with NVIDIA nvCOMP (a pip package)
  plus a Triton kernel for PNG's row filters; fully on the GPU, more
  work, and a new dependency. (c) Keep the single-threaded decode;
  the 3× target is then out of reach (≤ 2.9×), reported as missed.
- **Q2, existing INT8 attention for the probe.** Allow installing a
  published INT8 attention package into the project environment (pip,
  no system change) only to time it in the probe, never served?
  (Recommended: it tells us whether the kernel is worth writing before
  writing it.)
- **Q3, serving integration of part B.** Through a vLLM plugin with vLLM
  unpatched (recommended); if that proves impossible, ask again before
  patching vLLM.
- **Q4, roadmap amendment.** Accept the P2.2a / P2.2b text above,
  including the 1.5× attention and < 1.0 % F1 criteria for P2.2b?
  (Recommended; the F1 limit is the one P1.3 uses for quantization.)

## Decision log

- 2026-11-29 decision (owner): P2.2 does both, the image-preparation
  kernel as written and a second part aimed at the vision encoder
  (P2.1 decision log).
- 2026-11-29 finding (trace A, 10 encoder calls): FlashAttention-2 is
  71.2 % of the encoder's 626.4 ms kernel time; the estimate of
  ≈ 73 TFLOP/s for full attention over 18,240 patches is provisional
  until Nsight Compute confirms it.
- 2026-11-29 finding: with PNG decode on one CPU thread, part A's 3× is
  out of reach (≤ 621.9 / 217.2 ≈ 2.9×); hence Q1.
- 2026-11-29 decision (owner): spec accepted with Q1–Q4 as proposed.
  Q1: PNG decode on the CPU in parallel threads, everything after it on
  the GPU. Q2: an existing INT8 attention package may be installed into
  the project environment (pip) for timing in the probe only, never
  served. Q3: part B is served through a vLLM plugin, vLLM 0.33.0
  unpatched; ask again before any patch. Q4: roadmap amended to P2.2a /
  P2.2b as written above.
- 2026-11-29 decision (brief `p2-2b-probe`, approved by the owner): the
  probe runs before P2.2a. Verdict rule fixed before the run: INT8
  attention ≥ 1.5× faster than FlashAttention-2 on the encoder's real
  shapes → go; 1.0-1.5× → owner decides; not faster → stop. The accuracy
  glimpse does not decide.
- 2026-11-29 deviation (probe, method step 1): Nsight Compute counters
  need admin rights on this machine (`RmProfilingAdminOnly: 1`), which is
  a system change. The probe measures the attainable tensor-core rate
  with matrix-multiply microbenchmarks instead; Nsight Compute is asked
  for when P2.2a needs it.
- 2026-11-29 finding: vLLM 0.33.0's `MMEncoderAttention` is a `CustomOp`
  that consults out-of-tree overrides (`maybe_get_oot_by_class`), so a
  plugin can replace the vision attention without patching vLLM (Q3);
  to be confirmed when the kernel is served.
- 2026-11-29 correction (probe, peak): the first matmul peak run
  (10f1264) read B row-major with 32-wide K tiles, which understates INT8
  (133 TOPS); an ad-hoc check with K-contiguous B and 128-wide K tiles
  reached 174. The Triton peak kernel now stores B as N × K (as K is in
  `Q·Kᵀ`) with 128-wide K tiles added; the first result is kept in
  `build/p2.2/superseded/peak-10f1264.json` and the peak rerun.
- 2026-11-29 result (probe, peak; `artifacts/p2.2/probe/peak.json`,
  53ff4b1, 8192³, rule 1): BF16 with FP32 accumulation 77-79 TFLOP/s
  (cuBLAS, Triton); FP16 with FP16 accumulation 137 TFLOP/s (Triton);
  INT8 178 TOPS (Triton; `torch._int_mm` only 63). The card is
  power-limited under load (SM clock 1.55-1.9 GHz). The encoder's
  FlashAttention-2 at ≈ 74 TFLOP/s is ≈ 93 % of the attainable BF16 rate:
  the P2.1 estimate is confirmed. Attainable ceiling for INT8 `Q·Kᵀ` +
  FP16 `P·V` attention ≈ 2× FlashAttention-2.
- 2026-11-29 result (probe, capture; `artifacts/p2.2/probe/capture.json`):
  Q, K, V of all 24 encoder attention calls for `iso_a3_v1-0100010`
  (clean) and `iso_a3_v1-0100010-d2` (scan-damaged), PyTorch BF16 model
  with the served processor; shape 16 × 18,240 × 64 per tensor; 5.1 GB in
  `/data/drawing-extraction-vlm/p2.2/capture/`, SHA-256 per layer file in
  `capture.json`.
- 2026-11-29 result (probe, attention; `artifacts/p2.2/probe/attn.json`):
  on the real shape (layer 0 of the clean sheet, rule 1) FlashAttention-2
  as served (vLLM 0.33.0, `fa_version` 2) 18.34 ms p50 (74.3 TFLOP/s;
  the P2.1 trace gives 18.6 ms per layer), `sageattn` 1.0.6 (INT8 `Q·Kᵀ`
  with K smoothing, FP16 `P·V`) 9.78 ms p50 including a 0.10 ms K copy:
  **1.88× faster**. Error against an exact FP32 attention, all 24 layers
  of both sheets: FlashAttention-2 mean absolute 2.9e-4, worst-token
  cosine 1.00000; sageattn mean absolute 1.5e-3 (1.6-7.2× FA2's, by
  layer), whole-tensor cosine ≥ 0.99994, worst-token cosine 0.99829
  (layers 12, 16, 18 worst), max absolute 0.24 (outputs average 0.065 in
  magnitude). No difference between the clean and the damaged sheet.
- 2026-11-29 decision (verdict, rule fixed in the brief): **go**. INT8
  attention is ≥ 1.5× faster than FlashAttention-2 on the encoder's real
  shapes, so the P2.2b kernel is written. The accuracy glimpse does not
  decide; the full-benchmark F1 in the kernel phase does. The isolated
  timing does not yet show the in-encoder gain (quantization of Q and K
  and the layout around the call count there too).
- 2026-11-29 decision (P2.2b kernel, brief p2-2b-kernel approved): our
  kernel `src/drawing_extraction/kernels/int8_attention.py` uses one INT8
  scale per token and head for Q and K (finer than per block, and it needs
  no block alignment across packed images), K smoothed by a fixed-order
  per-image mean (deterministic), P·V in FP16 with FP16 sums per key block.
  The plugin (`plugins/vllm-int8-vitattn`, entry point only; logic in
  `drawing_extraction.kernels.vllm_plugin`) is installed into
  `/data/drawing-extraction-vlm/p2.2/plugin` and enabled per server by
  `PYTHONPATH`, `VLLM_PLUGINS=dx_int8_vitattn` and `DX_VIT_ATTN=fa|int8`; it
  registers an out-of-tree `MMEncoderAttention` subclass (vLLM's CustomOp
  `register_oot`), so vLLM stays unpatched.
- 2026-11-29 deviation (phase 1): the brief's identity check named 10
  drawings; `drawing-serve-bench` enforces rule 1 (≥ 20 warm-up, ≥ 200
  timed), so all 200 `dev` drawings were compared (stronger).
- 2026-11-29 correction (phase 1): the first passthrough run logged
  nothing from the plugin (its logger was outside `vllm.*`, so it had no
  handler); without proof the plugin was active the run is set aside in
  `build/p2.2/invalid/fa-c1-silent-plugin` (it also had 200/200 equal
  answers). Logger fixed in e2d07ea and the run repeated.
- 2026-11-29 result (phase 1, `artifacts/p2.2/kernel/fa-c1`, e2d07ea): the
  plugin registered in the engine process and served the encoder's
  attention through the inherited FlashAttention path
  (`DX vision attention: mode=fa backend=FLASH_ATTN path=inherited`); all
  200 first timed answers byte-equal to P1.3 E2 C = 1; 0.346 docs/s
  (P1.3 0.345).
- 2026-11-29 decision (phase 2 tuning, timing on layer 0 of the clean
  sheet, not the gate measurement): try 1 (V read in place as BF16 and
  converted in every query block) 11.59 ms, 1.59×; try 2 (V converted to
  FP16 once per call) 10.55 ms, 1.74×; try 3 (Q scale folded into the
  exponent: one fused multiply-add per score, exact since scales are
  positive) 10.27 ms, 1.80×; sageattn 9.78-9.86 ms. Tuning stopped at try 3;
  trial outputs in `build/p2.2/kernel-bench-try{1,2,3}.json`.
- 2026-11-29 result (phase 2, `artifacts/p2.2/kernel/layers.json`, 50216c7,
  rule 1, layer 0 of the clean sheet as vLLM hands it over): our full call
  (K mean, Q/K quantization, V conversion, attention) 10.32 ms p50 against
  FlashAttention-2 as served 18.49 ms: **1.79×**; sageattn 9.86 ms. Error
  against exact FP32 over all 48 captured layers: mean absolute 1.06e-3
  (FA2 2.9e-4, sageattn 1.46e-3 in the probe), whole-tensor cosine
  ≥ 0.99997, worst-token cosine 0.99897, max absolute 0.17.
- 2026-11-29 deviation (phase 3): the brief named a short 10-drawing trace
  as in the P2.1 probe; the trace was instead set up exactly like P2.1
  trace A (rule-1 run, 40 traced requests after 10), so the comparison is
  like-for-like. The P2.1 encoder figures (445.7 / 626.4 ms) were an ad-hoc
  10-call query; `drawing_extraction.engine.encoder_kernels` (tested) re-reads
  trace A over all 40 calls: 435.3 ms attention, 611.8 ms encoder. That is
  the baseline used.
- 2026-11-29 result (phase 3, gate point 2, `artifacts/p2.2/kernel/encoder-c1.json`,
  trace `int8-c1-20261129T201046Z`): attention kernel time per drawing
  inside the served encoder 435.3 → 227.3 ms (**1.91×**); with our added
  work (quantization 4.8 ms, V conversion ≈ 4.2 ms in "other") ≈ 236 ms,
  **≈ 1.84×**: gate point 2 met. Whole encoder 611.8 → 424.5 ms (1.44×);
  GEMMs 145.4 → 157.1 ms (not touched by the kernel; the card is power
  limited, so clocks differ between runs). Traced run 0.371 docs/s.
- 2026-11-29 finding (phase 3, `artifacts/p2.2/kernel/embeddings.json`):
  final vision embeddings of the 2 probe sheets (PyTorch encoder, merged
  2B weights) against the same encoder in FP32: BF16 SDPA (as served)
  mean cosine 0.9837 / 0.9913 (clean / damaged), our INT8 0.9831 / 0.9901;
  mean absolute error 7.46e-3 → 7.70e-3 and 5.07e-3 → 5.50e-3. Errors grow
  over the 24 layers for both; INT8 adds a few percent to BF16's own drift.
  The first version of this check compared INT8 with BF16 only and is kept
  in `build/p2.2/superseded/embeddings-bf16-only.json`.
- 2026-11-29 deviation (phase 2 vs Part B method step 3): unit parity used
  the probe's captures of 2 `dev` sheets (clean and scan-damaged, all 24
  layers each), as the approved brief set, not 20 sheets; the task metric
  over all 200 `dev` sheets is the deciding check. Parity is reported
  against exact FP32 with FlashAttention-2 BF16 alongside, rather than
  against FA2 alone.
- 2026-11-29 deviation (kernel design vs method step 2): Q and K scales are
  per token instead of per block (finer, allowed by the brief and by the
  failure behaviour), so no block alignment across packed images is needed.
- 2026-11-29 result (gate point 2, same session,
  `artifacts/p2.2/kernel/encoder-c1-same-session.json`): FlashAttention-2
  re-traced through the plugin passthrough with the same settings
  (`trace-fa-c1`, 39 encoder calls): 445.9 ms attention, 626.7 ms encoder
  per sheet (P2.1's 445.7 / 626.4). INT8: 227.3 ms (1.96×); with
  quantization 4.8 ms and V conversion ≈ 3.4 ms extra in "other",
  ≈ 235.5 ms (≈ 1.89×). Whole encoder 1.48×. **Met.** The trace-A
  comparison (`encoder-c1.json`, 1.91× / 1.44×) is kept as a second view.
- 2026-11-29 result (gate points 3-4, `artifacts/p2.2/kernel/summary/`):
  E2 with the INT8 kernel on all 200 `dev` sheets: critical F1 0.9880 at
  C = 1 and C = 32, equal to P1.3 (± 0.00 %, gate point 3 **met**);
  documents/s 0.372 (P1.3 0.344, +8.1 %) and 1.054 (P1.3 0.853, +23.5 %),
  p99 latency 3.67 s / 46.1 s (3.95 / 58.3). 197/200 and 199/200 answers
  byte-equal to P1.3.
- 2026-11-29 question (owner): make the INT8 kernel part of the frozen
  serving configuration, or keep it opt-in until the `test` run? The
  brief puts this out of scope for the agent.
- 2026-11-29 decision (P2.2a start): Plan Brief `p2-2a-prep` approved by
  the owner; Nsight Compute (gate point 3) is deferred until the owner
  enables the driver's profiling setting; gate points 1-2 run now.
- 2026-11-29 finding (P2.2a reference): the reference resize is
  torchvision's uint8 antialiased bicubic on the CPU (torch 2.14.0), i.e.
  fixed-point int16 weights (here 14 bits, ≤ 4 taps, a = -0.5) with uint8
  rounding and clamping; only the vertical pass runs (1810 → 1824, width
  2560 kept). A Python mirror of that arithmetic is bit-identical to
  `tvF.resize` on all 200 `dev` sheets. The normalization is
  `(x - 127.5) / 127.5` in FP32 (`tvF.normalize`), output FP32.
  Consequence: a one-level uint8 difference is 2/255 = 0.0078 > 1e-3, so
  parity at `atol=1e-3` means a bit-exact resize.
- 2026-11-29 decision (P2.2a output dtype, brief clarification): the
  kernel writes FP32 (the tensor the reference hands to the GPU; gate
  point 1 and the gate-point-2 timing) or BF16 (what the encoder consumes);
  BF16 is compared with the reference rounded to BF16 and reported. The
  `atol` is unchanged.
- 2026-11-29 correction (P2.2a reference, supersedes the normalization and
  output-dtype parts of the two lines above): vLLM 0.33.0 serves Qwen3.5 with
  `mm_device_do_normalize` on (its default), so the processor runs with
  rescale and normalize off and the served `pixel_values` are **uint8**
  patches (18,240 × 1,536, 28 MB per sheet); P2.1's S3 moved uint8. The GPU
  then applies `FusedMMInputNorm` (`x · weight + bias` in FP32, weight =
  fl32(1/255) / 0.5, bias = -1, emitted in the encoder's BF16). The
  reference for gate point 1 is therefore the served uint8 tensor (kernel
  mode uint8) and vLLM's own input-norm kernel applied to it, in BF16 and
  FP32 (kernel modes fusing the normalization). The brief's estimate of a
  ≈ 110 MB FP32 tensor per sheet was wrong; the H2D reduction is 28 MB →
  4.6 MB. `atol` and the gate are unchanged.
- 2026-11-29 decision (P2.2a timing mode): gate point 2 is timed with the
  kernel emitting the normalized BF16 tensor (it does the served path's
  S1-S3 plus the GPU input norm, so it is the conservative comparison);
  uint8 mode is reported alongside.
- 2026-11-29 result (gate point 1, `artifacts/p2.2/prep/parity.json`,
  af3d208): all 200 `dev` sheets bit-identical to the served path in uint8,
  BF16 and FP32 (0 differing elements); grid and prompt tokens equal.
  **Met.** The served uint8 tensors are kept compressed with their sha256
  in `/data/drawing-extraction-vlm/p2.2/prep-ref` (299 MB).
- 2026-11-29 decision (P2.2a decode): the GPU path decodes the grayscale PNG
  without the RGB conversion (`decode_gray`); the kernel writes the three
  equal channels. Same pixels (gate point 1), less CPU work. Decode threads
  16 (B = 8 uses 8).
- 2026-11-29 result (gate point 2, `artifacts/p2.2/prep/summary.md`):
  B = 8 S1 + S2 + S3 p50 80.8 ms ≤ 207.3 ms, **met** (7.7× vs P2.1,
  7.6× vs the same-session 613.1 ms); B = 32 235.8 vs 2478.1 ms (10.5×).
  PNG decode is 80 % of the new time; the kernel 0.113 ms per sheet.
- 2026-11-29 finding (gate point 3): `ncu` fails with ERR_NVGPUCTRPERM;
  `scripts/p2_2a_ncu.sh` refuses to run while `RmProfilingAdminOnly` is 1.
  Counted minimum GPU-side bytes for 8 sheets 522 MB vs 897 MB are
  reported as counted, not as the gate measurement. **Open**, for the
  owner.
- 2026-11-30 decision (owner): the P2.2a kernel is not served; it stays a
  measured prep-bench path (it would save ≈ 60-70 ms of a 2.9 s request at
  C = 1 and nothing at C = 32). Gate point 3 runs after the owner enables
  the GPU counters.
- 2026-11-30 result (gate point 3, `artifacts/p2.2/prep/ncu/summary.json`,
  3eb72f0, Nsight Compute 2025.3.1): with the counters enabled by the owner
  (`RmProfilingAdminOnly: 0`), one batch of 8 `dev` sheets: GPU-side bytes
  500.5 MB (fused kernel 38.6 read + 424.8 write, H2D 37.1 counted) vs
  875.2 MB (vLLM input norm 225.7 read + 425.4 write, H2D 224.1 counted),
  1.75× lower. **Met.** Measured writes are ≈ 23 MB below the 448 MB BF16
  output, the part still in the 6 MB L2 per kernel at its end; same for
  both sides.
- 2026-12-04 decision: the P2.2b `test` run is E2 with `DX_VIT_ATTN=int8`
  at C = 1 and C = 32, as on `dev`. It runs once on the combined `test`
  root with `--timed 540` (`scripts/test_runs_p1_3_p2_2.sh`; the run
  script `scripts/p2_2_serve_run.sh` now takes the root and the split from
  `DX_BENCH` / `DX_SPLIT`, and defaults to `dev` as before). It is compared
  with E2 on `test` from P1.3.
- 2026-12-04 question: the P2.2b `test` runs (E2 + INT8 attention at C = 1
  and 32) were not started. They use the same benchmark client, whose
  truncation rule aborted both P1.3 `test` runs on real pages (see the P1.3
  decision log, same date). They wait for the owner's decision there.
- 2026-12-05 decision: the question above is answered in the P1.3 decision
  log (owner, 2026-12-05: cut-off answers scored as wrong and counted,
  `--allow-truncated`).
- 2026-12-05 result: E2 + INT8 vision attention (`DX_VIT_ATTN=int8`) scored
  once on the combined `test` root at C = 1 and C = 32 (540 timed
  requests each, driver 580.196.07, `rtx3090_server`, clean tree, first
  try; 09:56–10:44). Critical F1: C = 1 0.8866 [0.862, 0.910], C = 32
  0.8860 [0.861, 0.909], against E2 at C = 32 on `test` 0.8878 (P1.3,
  same session and driver). Relative loss 0.13 % and 0.20 %: **gate point
  3 (< 1.0 %) is met on `test`**. Synthetic 0.911 / 0.911, real 0.230 /
  0.234 (E2 0.913 / 0.234). Cut-off answers, all on real sheets: 3 at
  C = 1 (p023, p025, p056), 3 at C = 32 (p023, p056, p080); E2 had 4.
  Documents/s on `test` (with real sheets, not the gate's `dev` number):
  0.338 at C = 1, 0.894 at C = 32 (E2 at C = 32: 0.805). Artifacts
  `artifacts/p2.2/test/int8-c1/`, `int8-c32/`. The kernel stays opt-in, as
  decided; serving it by default is the owner's call.
- 2026-12-05 decision (agent, delegated by the owner): the INT8 vision
  attention stays opt-in (`DX_VIT_ATTN=int8`) and does not become the
  default serving configuration. Why: (1) its gain on `test` is modest
  (+11 % documents/s at C = 32; none to measure at C = 1), (2) it relies on
  a plugin tied to vLLM internals of one version, which makes a published
  default fragile, and (3) any retrained student (the real-drawing work)
  would need its accuracy re-checked first. P1.4 reports both
  configurations in the cost calculator; this can be revisited after a
  new student is frozen.
