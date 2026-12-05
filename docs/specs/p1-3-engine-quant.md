# Spec P1.3 — inference engine and INT4 quantization

**Status:** accepted 2026-11-28 (owner, Q1–Q3 answered as proposed).
Unattended GPU runs still need an approved Plan Brief.
**Parent:** [`docs/roadmap.md`](../roadmap.md) gate `P1.3`; student from
[`p1-2-finetune.md`](p1-2-finetune.md) (decision log 2026-11-28); engine
and quantization method in [`ADR 0003`](../adr/0003-engine-and-quantization.md).

## Problem

Serve the frozen `P1.2` student faster and in less memory than plain
PyTorch, without losing accuracy. The roadmap gate, unchanged:

> PyTorch BF16 vs vLLM BF16 vs vLLM / TensorRT-LLM INT4 W4A16 (Marlin) at
> 1, 8 and 32 concurrent requests. Criterion: at least 3.5× throughput
> (documents/s) and at least 45 % lower VRAM, with extraction-accuracy
> degradation below 1.0 % relative to BF16.

This spec states exactly what is measured and how, so the gate is
checkable before any number exists.

## Model (Q1, owner 2026-11-28)

**Decided:** the gate is judged on the frozen student, `Qwen/Qwen3.5-2B`
(rev `15852e8c16360a2fea060d615a32b45270f8a8fc`) with the run-1 LoRA merged
(`build/p1.2/r1-2B/adapter`, adapter SHA-256 `65f9d0f7…`). The merged 4B
(run 1) is measured the same way as a secondary result, reported beside
it but not used to pass the gate.

The merged weights are saved once as a plain Hugging Face checkpoint
(`build/p1.3/ckpt/qwen3.5-2b-r1-merged/`, file SHA-256 recorded) so all
three engines load the same bytes. Check: every tensor equals the
on-the-fly `--merge-adapter` model bit for bit.

**Expectation, stated before measuring:** the 2B may not reach the VRAM
criterion. Its tied 248k × 2048 embedding (≈ 1.0 GB) and the vision tower
(≈ 0.6 GB) stay BF16 under W4A16 (ADR 0003), so only ≈ 1.3 B of ≈ 2.1 B
weights shrink. Rough estimate at concurrency 1: PyTorch BF16 ≈ 5.7 GB
(5.07 GiB allocated in `P1.2` plus the CUDA context), vLLM W4A16
≈ 3.5–4 GB, i.e. 30–40 % lower. The 4B (≈ 10.6 GB → ≈ 5.3 GB) is
expected to pass this part. If the 2B misses, the gate is reported as
missed for the 2B. It is not changed, and the student is not switched
after seeing the numbers.

## Engines

| ID | Engine | Weights | Notes |
|---|---|---|---|
| E0 | PyTorch BF16 (the existing `TransformersBackend`, transformers 5.5.0, fla-core 0.6.0, SDPA) | merged checkpoint, BF16 | the reference for every ratio |
| E1 | vLLM BF16 | merged checkpoint, BF16 | engine effect alone |
| E2 | vLLM W4A16 (GPTQ, Marlin kernels) | quantized from the merged checkpoint | the gate candidate |

TensorRT-LLM is not run. The roadmap allows either engine ("vLLM /
TensorRT-LLM"), and ADR 0002's support check found no TensorRT-LLM path
for dense Qwen3.5 on Ampere. This is recorded in ADR 0003.

**Environments.** vLLM and llm-compressor pin their own torch and
transformers versions, so each gets its own uv project with a committed
lock: `envs/vllm/` and `envs/quant/`. Each is pinned to the newest release
that is at least two weeks old and passes the probe below. The main
package, and therefore the frozen benchmark, keeps its own lock
unchanged. The benchmark client in the main package talks to the vLLM
server over HTTP (OpenAI-compatible API, stdlib only) and never imports
vLLM.

## Quantization (E2)

- **Method:** llm-compressor `oneshot` GPTQ, W4A16, symmetric, group size
  128, saved in the `compressed-tensors` format that vLLM serves with
  Marlin on SM 8.6.
- **Not quantized**, following the official Qwen3.x recipes: the vision
  tower (`visual`), the embedding / `lm_head` (tied) and the Gated
  DeltaNet `linear_attn` projections, whose shapes break the 4-bit
  kernels. Quantized: the full-attention projections and every MLP. A
  smaller ignore list (for example DeltaNet `out_proj` quantized) is a
  later ablation, logged.
- **Calibration data:** 256 sheets from fresh `train` seeds starting at
  1 500 000. They are disjoint from every training set so far (seeds
  1 000 000 – 1 002 099) and from the lock, which the contamination guard
  checks. Each calibration sample is image + `extract-v3` prompt + the
  generator's answer, so calibration sees the real output format. `dev`,
  the selection set and `test` are never used to calibrate.
- If W4A16 fails the accuracy criterion on `dev`, the next step is AWQ
  (same ignore list), decided in the decision log before any `test` run.
  Only one configuration reaches `test` (P1.1 rule).

## Requests, decoding, prompt (same for E0–E2)

- **Request set:** the 200 `dev` sheets (`p1.0-synthetic-v1`) resized to
  2560 px long side with the harness's `resize_long_side`, prompt
  `extract-v3`, same chat template with `enable_thinking=False`. The probe
  checks that vLLM builds the same 5552 prompt tokens as E0.
- **Decoding:** greedy (temperature 0), `max_new_tokens` 4096, no
  constrained decoding. Prefix caching is off, so every request does its
  full prefill as in E0.
- **vLLM settings:** `max_model_len` 9728 (5552 prompt + 4096 output,
  rounded up to a block size), `max_num_seqs` = concurrency, CUDA graphs on
  (default), every other flag recorded.

## Concurrency and the PyTorch baseline (Q2, owner 2026-11-28)

Closed loop: C clients, C ∈ {1, 8, 32}. Each client sends its next request
as soon as its previous one is answered. Sheets are cycled in a fixed
order.

**Decided:** E0 at C > 1 uses batched `generate`. Requests are collected
into batches of up to C (left padding, same greedy decoding), the best
plain PyTorch can do without a serving engine. If a batch of 32 runs out
of memory, the largest batch that fits is used and recorded as "does not
fit at 32". The alternative, E0 serving one request at a time at every C,
would make every vLLM ratio look larger than the engine really earns.

## Measurements

Per (engine, model, C), following AGENTS.md rules 1, 2, 4 and 5:

- **Timing (rule 1):** max(20, 2·C) warmup requests, then
  max(200, 10·C) timed requests (200 / 200 / 320). The clock starts with
  the resized PNG bytes in memory and stops when the full answer text has
  arrived. For vLLM this includes HTTP, image decode and the processor;
  E0 is timed with the same scope, so the P1.2 latency numbers (which
  exclude the processor) are not reused. E0 synchronizes CUDA at both
  boundaries. For E1/E2 the response is only complete after the GPU work,
  so client-side `perf_counter` is valid.
- **Throughput:** documents/s = timed completions ÷ time from the first
  timed request sent to the last timed answer received. Also reported:
  p50 / p95 / p99 seconds per request, output tokens/s, truncations.
- **VRAM:** peak GPU memory of the engine process, sampled by
  `nvidia-smi --query-compute-apps` every 100 ms during the timed phase
  (CUDA context included, same tool for all engines). vLLM does not run
  with its default 90 % `gpu_memory_utilization`, which would make every
  vLLM number ≈ 21 GB. Its KV cache is set to exactly what C sequences of
  `max_model_len` need (`kv_cache_memory_bytes`, computed from the model
  config and recorded). The engine-reported split (weights / activations /
  KV / CUDA graphs) is recorded too.
- **Accuracy:** each engine's outputs for all 200 `dev` sheets, once at
  C = 1 and once at C = 32 (batching can change results), scored with
  evaluator `1.1.0`: critical F1 with intervals, schema validity,
  absent-field FPR, tolerance/fit F1, byte-identical outputs against E0.
- **Parity (rule 2):** for E1 and E2 against E0, on 50 `dev` sheets, the
  max abs error of the top-20 log-probabilities at the first answer
  position, plus the task-metric change over the complete `dev` (and later
  `test`) split.
- **Provenance:** git commit and dirty flag, `rtx3090_server`, GPU,
  driver, CUDA, engine and library versions, checkpoint and quantized
  model SHA-256, calibration seeds, every engine flag, exact commands.

## The gate, made checkable (Q3, owner 2026-11-28)

**Decided**, fixed before any measurement:

| Criterion | Compared | Where | Pass |
|---|---|---|---|
| Throughput | E2 ÷ E0, documents/s | C = 32 | ≥ 3.5× |
| VRAM | 1 − E2 ÷ E0, peak process memory | C = 1 | ≥ 45 % lower |
| Accuracy | (F1(E0) − F1(E2)) ÷ F1(E0), critical F1 | C = 32 outputs | < 1.0 % |

Why these points: throughput matters for batch work, so it is judged
where batching is used. VRAM at C = 1 is the memory needed to hold one
working copy of the model. At C = 32 it would mostly measure KV cache and
activations, which W4A16 does not shrink, and the E0 batch may not fit at
all. Accuracy is judged on the outputs of the same high-concurrency run
that delivers the throughput. Every number is still reported at
C = 1, 8 and 32, for E0, E1 and E2, whatever it shows.

**`dev` vs `test`:** development and the go/no-go before `test` use
`dev`. The gate is judged on `test` (accuracy criterion), scored once for
the frozen E2 configuration and E0, after `P1.0` acceptance, as for
P1.1 / P1.2. Throughput and VRAM come from the `dev` request set, because
timing is not tuning.

**Expected results, written before measuring** (estimates, not claims):

- vLLM's continuous batching and CUDA graphs should carry most of the
  throughput gain, and W4A16 little. Prefill of ≈ 5.5k tokens per sheet is
  compute-bound, and Marlin at large batch is roughly BF16 speed. E1 is
  reported so this split is visible.
- 3.5× over a batched E0 at C = 32 is uncertain. A batched `generate`
  waits for the longest answer in each batch (236–779 output tokens), so
  E0 may stay well below vLLM, but this is not known yet.

## Failure behaviour

- vLLM fails to load the model, or the prompt-token check fails: stop,
  record in the decision log, no fallback to another engine without a spec
  change.
- Out-of-memory at a concurrency: recorded as "does not fit", no CPU
  offload.
- A request error or truncation during timing aborts the run. An existing
  result file is never overwritten. Exception (owner, 2026-12-05): the
  `test` accuracy runs pass `--allow-truncated`. A cut-off answer is then
  kept and parsed like any other, as `drawing-predict` does. One that does
  not parse is scored as invalid. The run records how many timed requests
  and how many scored answers were cut off, and which sheets
  (`summary.truncated`, `truncated_scored_answers`, `truncated_sheets`).
  Without the flag the rule is unchanged.
- Non-determinism: 10 sheets at C = 1 run twice per engine. Different text
  is investigated before any result is reported.

## Acceptance

- [x] Spec and ADR 0003 accepted by the owner (Q1–Q3 answered).
- [x] Merged 2B saved as a checkpoint; bit-exact against `--merge-adapter`.
- [x] Probe: vLLM env locked; it loads the checkpoint, gives the same
      prompt token count, and answers 10 `dev` sheets; result logged.
- [x] Benchmark client (`drawing-serve-bench`) tested without a GPU: fake
      OpenAI server, closed-loop concurrency, rule-1 counts, percentiles,
      abort on error, refusal of `test` without `--allow-test`.
- [x] VRAM sampler and the batched E0 path tested (CPU / fake where
      possible).
- [x] W4A16 checkpoint built with the guarded calibration set; data card.
- [x] `dev`: E0, E1, E2 at C = 1, 8, 32, timing, VRAM, accuracy, parity;
      secondary 4B run; summary table from the artifacts.
- [x] Configuration frozen in the decision log before `test`.
- [x] After `P1.0` acceptance: E0 and E2 accuracy on `test`; gate met or
      not, reported either way.
      (2026-12-05: accuracy met, E2 loses 0.33 %; decision log.)
- [x] `ruff`, `mypy --strict`, `pytest` pass.

## Outputs

`artifacts/p1.3/<engine>/<model>/c<C>/`: `run.json` (provenance above),
`requests.jsonl` (per-request timing, tokens, status), `vram.jsonl`
(samples), `summary.json`, predictions and metrics for the accuracy runs.
Checkpoints and the quantized model stay in `build/` (outside git),
identified by SHA-256. Publication is `P1.4`.

## Risks

- **Disk:** 28 GB free. The vLLM and quant environments (each with its own
  torch, ≈ 5–8 GB), the BF16 checkpoints (2B ≈ 4.3 GB, 4B ≈ 9 GB) and the
  W4A16 models (≈ 2.5 / 3.5 GB) together come close to that. The 4B
  secondary run may need space freed first, which is an owner decision.
- **vLLM numerics differ from PyTorch** (other kernels, batching). E1
  shows the size of this effect separately from quantization.
- **Hybrid model in vLLM:** Gated DeltaNet state handling is newer code
  than plain attention, and the probe is the first real test here.
- **Runtime:** roughly 6–10 GPU hours for all `dev` runs. Every
  unattended block over about 1 h needs an approved Plan Brief.

## Out of scope

Custom kernels, nsys profiling and GPU preprocessing (`P2.1`, `P2.2`). FP8
(not native on SM 8.6). Speculative decoding, constrained decoding,
multi-GPU, the 0.8B and 9B. The unit-economics calculator (`P1.4`).

## Owner decisions

- 2026-11-28 Q1: gate judged on the merged 2B; merged 4B measured as a
  secondary result.
- 2026-11-28 Q2: PyTorch baseline at C > 1 uses batched `generate`.
- 2026-11-28 Q3: throughput at C = 32, VRAM at C = 1, accuracy on the
  C = 32 outputs; all numbers reported at C = 1, 8, 32.

## Decision log

- 2026-11-28 decision: spec drafted for the frozen merged 2B; vLLM is the
  only engine (no TensorRT-LLM path for dense Qwen3.5 on Ampere, ADR 0002
  support check); vLLM docs list `Qwen3_5ForConditionalGeneration` in
  releases 0.19–0.26 (desk check, not yet run here).
- 2026-11-28 decision (owner): spec and ADR 0003 accepted; Q1–Q3 as proposed.
- 2026-11-28 decision: large P1.3 files live on the new `/data` partition
  (196 GB; the root disk has 28 GB free). `build/p1.3` is a symlink to
  `/data/drawing-extraction-vlm/p1.3`. The engine venvs and their uv cache
  are under `/data/drawing-extraction-vlm/` (`scripts/p1_3_env.sh`).
- 2026-11-28 decision: vLLM pinned to 0.33.0 (2026-11-02, the newest release
  at least two weeks old; 0.34.0 is from 2026-11-16) in `envs/vllm/`, lock
  committed. It brings torch 2.14.0+cu130 and transformers 5.20.2. On this
  machine it sees SM 8.6 and registers `Qwen3_5ForConditionalGeneration`.
- 2026-11-28 deviation: the first merged checkpoint (`save_pretrained` after
  PEFT `merge_and_unload`) had mangled tensor names
  (`model.language_model.language_model.language_model.*`,
  `model.language_model.visual.*`). transformers read them back, so the
  reload check passed, but vLLM refused to load the file. The saver now writes
  the weights under the base checkpoint's own names, checked name by name
  (`checkpoint_tensors`, unit-tested with the mangled case). It copies the
  base's other files unchanged and the 15 `mtp.*` tensors as they are. The
  bad checkpoint was deleted, since it is rebuilt from the adapter.
- 2026-11-28 finding: the base checkpoint stores 36 tensors in FP32 (DeltaNet
  `A_log` and `linear_attn.norm.weight`). The PyTorch harness loads with
  `dtype=bfloat16` and so has always run them rounded to BF16 (P1.1, P1.2).
  The merged checkpoint keeps them in FP32 as in the base, after checking
  that the merged value equals the base rounded to BF16 (untouched by the
  merge). E0 loads the checkpoint the same way as before, so its behaviour
  is unchanged; vLLM gets the official layout.
- 2026-11-28 deviation: vLLM's FlashInfer top-k/top-p sampler JIT-compiles
  and needs `nvcc`, which is not installed. Engine scripts set
  `VLLM_USE_FLASHINFER_SAMPLER=0` (vLLM's PyTorch sampler). Decoding is
  greedy, so the sampler does not change any answer. Attention: FLASH_ATTN
  for the language model and the vision tower (vLLM's choice, recorded).
- 2026-11-28 result: probe, E1 (vLLM 0.33.0 BF16) with the merged-2B
  checkpoint (`build/p1.3/ckpt/qwen3.5-2b-r1-merged`, 632 tensors, 150
  changed by the merge, commit `7dc6f82`), first 10 `dev` sheets at 2560 px
  (`scripts/p1_3_probe.sh`). The model loads (4.18 GiB weights). The prompt
  is 5552 tokens on every sheet, the same as E0. All 10 answers are
  identical to the P1.2 PyTorch run after stripping trailing whitespace;
  0/10 are byte-identical, and each vLLM answer is 2 tokens shorter.
- 2026-11-28 finding: the PyTorch harness stops only at `<|endoftext|>`
  (248044, the config's `eos_token_id`). After the answer it therefore also
  generates `<|im_end|>` and `\n`: 2 extra decode steps per sheet in P1.1
  and P1.2, with no effect on any score (the parser strips whitespace).
  vLLM stops at `<|im_end|>` (248046), the end of turn that training
  taught. Decision for P1.3: E0 stops at `{<|im_end|>, <|endoftext|>}` like
  vLLM, so decoding is like-for-like (rule 5). P1.1/P1.2 numbers are not
  re-run; the effect is ≈ 2 of ≈ 480 output tokens.
- 2026-11-28 check: E0 batched `generate` (`generate_batch`, left padding,
  stop at `<|im_end|>`), first N `dev` sheets in one batch
  (`build/p1.3/smoke/torch_batch_check*.json`). Answers equal the P1.2 run
  (whitespace stripped) at N = 1, 4, 8, 16, 17, 18, 19 (all N of N). Peak
  allocated 5.1 / 7.6 / 10.9 / 17.7 / 19.3 / 20.2 GiB at N = 1 / 4 / 8 /
  16 / 18 / 19. N = 20, 24 and 32 run out of memory. So E0 at C = 32
  runs batches of at most 19, recorded as "does not fit at 32"; if a long
  run still runs out of memory (fragmentation), it is rerun at 18 and logged.
- 2026-11-28 decision: E0's batcher waits up to 20 ms for more requests
  before it closes a batch. Without the wait, closed-loop clients that
  resubmit a few microseconds late split every batch in two (seen in the
  unit test).
- 2026-11-28 check: smoke run, E1 at C = 8 on `dev` (`build/p1.3/smoke/`,
  not a result; commit `97e8010`). The KV budget of 8 × 9728 tokens gives
  vLLM room for 8.29 sequences. 20 warmup + 200 timed, no error or
  truncation. 0.714 documents/s, p50 10.7 s, p99 17.8 s, peak 6830 MiB.
  Answers: 197/200 equal to E0 (P1.2 run), critical F1 0.9933 vs 0.9938.
- 2026-11-28 deviation (correction): the spec and ADR 0003 say the ignore list
  follows "the official Qwen3.x recipes". That is only partly true. The
  llm-compressor Qwen3.8-27B W4A16 example runs AWQ, then GPTQ, and leaves
  out only the vision tower, `lm_head`, `embed_tokens` and DeltaNet
  `in_proj_a` / `in_proj_b`. So it does quantize the DeltaNet
  `in_proj_qkv`, `in_proj_z` and `out_proj`, and it calibrates on text
  only. E2 stays as accepted (GPTQ only, every `linear_attn` projection in
  BF16, image calibration). The official recipe, with AWQ and the narrower
  ignore list, becomes the first logged variant: it shrinks more of the 2B,
  which matters for the VRAM criterion.
- 2026-11-28 decision: calibration set `build/p1.3/calib-v1`
  (`drawing-train-data --first-seed 1500000 --drawings 128 --val-drawings
  1`, guarded against the P1.0 lock, 256 sheets, 0 failed drawings). The
  minimum `val` slice of 1 drawing is unused. The selection set uses
  another template (`iso_a3_s1`), so it cannot overlap.
- 2026-11-28 decision: quantization environment `envs/quant/`:
  llm-compressor 0.15.0 (2026-10-28, the newest release at least two
  weeks old), compressed-tensors 0.20.1, torch 2.14.0 and transformers
  5.20.2 (the vLLM environment's versions). The main package is installed
  editable for the shared prompt and resize code. Script
  `scripts/p1_3_quantize.py`: GPTQ through llm-compressor's sequential
  pipeline, one decoder layer at a time; calibration samples are fed as a
  DataLoader (image + prompt + answer).
- 2026-11-28 result: E2 checkpoint `build/p1.3/ckpt/qwen3.5-2b-r1-merged-w4a16`
  (`scripts/p1_3_quantize.py` at `05f5f1c`, 1025 s, clean tree): 96 linear
  layers in INT4 (72 MLP, 24 full-attention q/k/v/o), group 128,
  `pack-quantized`; DeltaNet, vision, embeddings and MTP left BF16 (MTP
  copied by llm-compressor). 2.9 GB on disk vs 4.3 GB. vLLM 0.33.0 picks
  `MarlinLinearKernel`; weights take 2.79 GiB vs 4.18 GiB for E1 (−33 %).
  Probe on 10 dev sheets (`build/p1.3/probe/vllm-w4a16-2b.json`): prompt
  5552 tokens on all, 10/10 answers equal to E0 after whitespace strip.
  Since weights shrink by a third and the vision part, activations and KV
  stay the same, the whole-process VRAM cut at C=1 will likely fall short
  of 45 %. The serving runs measure it.
- 2026-11-28 deviation: the KV budget is formula × 1.05 + 32 MiB (was
  × 1.05). At C = 1 vLLM 0.33.0 refused to start: it needs about 10 % over
  the formula, because the attention block is 544 tokens and pages are
  padded to the DeltaNet state size, a fixed cost per sequence that 5 %
  does not cover at C = 1. With the 32 MiB it reports room for 1.24
  sequences at C = 1. It still checks room ≥ C at every launch. This adds
  ≤ 32 MiB to every vLLM memory number. Measuring runs restarted from zero.
- 2026-11-28 deviation: the first three E0 runs went without fla-core: the
  runner's `uv sync --extra gpu` removed the `train` extra that holds it,
  and transformers fell back to the slow PyTorch DeltaNet path. That breaks
  the E0 definition above and makes every E2/E0 ratio look too good.
  They scored 0.070 / 0.282 / 0.363 docs/s at C = 1 / 8 / 32, peak
  5966 / 14956 / 23370 MiB. Moved to `build/p1.3/invalid/` and not
  reported. The runner now syncs `--extra gpu --extra train` and refuses to
  start without `fla`, and the three E0 runs and E0 parity are rerun. The
  six vLLM runs are not affected.
- 2026-11-28 result (dev, 2B, `artifacts/p1.3/summary-2b.md`): docs/s at
  C = 1 / 8 / 32: E0 0.078 / 0.316 / 0.433, E1 0.268 / 0.716 / 0.829, E2
  0.344 / 0.786 / 0.853. Peak VRAM at C = 1: E0 5958, E1 5860, E2 4422
  MiB. Critical F1 at C = 32: E0 0.9928, E1 0.9938, E2 0.9880. Gate on
  dev: throughput 1.97× (needs 3.5×) fails; VRAM −25.8 % (needs 45 %)
  fails; accuracy loss 0.49 % (needs < 1 %) passes. Parity (50 sheets,
  first answer token): top-1 agrees on 50/50 for E1 and E2. Max abs
  error over the top-20 is 0.56 (E1) and 2.81 (E2), only on tail tokens;
  for the top-1 token it is 9e-6 and 2e-4. The first token is almost
  certain (log-prob ≥ −7e-5), so this parity point is weak evidence; the
  full-split task metric above carries the parity claim.
- 2026-11-28 finding: batching changes E0 outputs a little (critical F1
  0.9938 at C = 1, 0.9923 at C = 8, 0.9928 at C = 32; left padding in
  batched `generate`). vLLM E1 stays at 0.9938–0.9943.
- 2026-11-28 finding: vLLM flattens out after C = 8 (0.72 → 0.83 docs/s).
  Each sheet is ≈ 5.5k prompt tokens plus a vision encoder pass, so
  prefill dominates and is compute-bound. W4A16 helps at C = 1 (+28 %)
  and barely at C = 32 (+3 %), as expected before measuring.
- 2026-11-28 deviation: the official-recipe variant (brief phase 3; the 2B
  misses the VRAM target) hit CUDA OOM at decoder layer 2. AWQ caches each
  layer's inputs on the GPU by default, the quant env has no fla-core, and
  the PyTorch DeltaNet fallback needs a lot of memory at 5.5k tokens.
  AWQ's `offload_device` is now `cpu`. It only changes where the cache is
  stored; the recipe, the 256 calibration sheets and the sequence lengths
  stay the same.
- 2026-11-28 deviation (follow-up): with the cache offloaded to CPU, the
  kernel OOM-killed the process at 30 GB RSS (the host has 31 GB). So the
  cache stays on the GPU, and the quant env gets `fla-core==0.6.0` (the
  main env's pin) for its DeltaNet kernels, which need much less
  activation memory than the PyTorch fallback. Calibration data and the
  recipe are unchanged. If this still does not fit, the next step would be
  fewer calibration sheets, which changes the calibration data, so the
  owner decides (brief).
- 2026-11-28 decision (owner): phase 3 of the brief (official-recipe
  variant) is skipped. With all 256 calibration sheets, AWQ's layer-input
  cache does not fit: on the GPU it filled 23.5 GB at sheet 180 of 256
  (with fla-core), and offloaded to CPU it was OOM-killed at 30 GB RAM.
  It could not close the gap anyway. The recipe also quantizes the
  DeltaNet `in_proj_qkv`, `in_proj_z` and `out_proj` (377.5 M params,
  720 MiB BF16), saving about 520 MiB. That puts E2 at C = 1 near 3.9
  GiB, about 34 % below E0's 5958 MiB, against a 45 % target (≤ 3277
  MiB). Embeddings (970 MiB), the vision tower (632 MiB), the CUDA
  context and activations stay. Throughput is decided by prefill, not
  weights. Next is phase 4 (the 4B, secondary).
- 2026-11-28 deviation: the 4B GPTQ run reached 29 GB of host RAM on
  layer 1 and was stopped before the OOM killer acted. The sequential
  pipeline keeps every calibration sample's subgraph inputs in CPU RAM,
  and `pixel_values` is FP32 (107 MiB per sheet, 27 GB for 256), next to
  the offloaded 4B weights (9.3 GB). The calibration loader now hands over
  `pixel_values` in BF16. `Qwen3_5VisionPatchEmbed.forward` casts to the
  BF16 weight dtype first, so the model sees bit-identical values. The
  2B W4A16 checkpoint (FP32 cache) is equivalent and not rebuilt.
- 2026-11-28 result: 4B checkpoints. Merged: `build/p1.3/ckpt/qwen3.5-4b-r1-merged`,
  738 tensors verified, adapter `build/p1.2/r1/adapter`, base revision
  `851bf6e8`. W4A16: `…-4b-r1-merged-w4a16`, same recipe and calibration
  as the 2B (BF16 pixel cache), 1471 s, host RAM peak 22.2 GB.
- 2026-11-28 decision: E0 4B batch limits. The batch check (dev sheets 1–N,
  answers equal to P1.2) gave peak 17.0 GiB at batch 8, 21.2 GiB at 12, and
  OOM at 16. The 2B serving runs peaked ≈ 2.6 GB above their batch-check
  peak (longer answers, CUDA context), so the 4B runs with max batch 8 at
  C = 8 and 10 at C = 32. A mid-run OOM retries one smaller.
- 2026-11-29 result (dev, 4B, secondary, `artifacts/p1.3/summary-4b.md`):
  docs/s at C = 1 / 8 / 32: E0 0.058 / 0.234 / 0.249, E1 0.133 / 0.435 /
  0.526, E2 0.198 / 0.500 / 0.542. Peak VRAM at C = 1: E0 10510, E1 10500,
  E2 7000 MiB. Critical F1 at C = 32: E0 0.9995, E1 0.9995, E2 0.9990.
  Gate numbers: throughput 2.18× (needs 3.5×), VRAM −33.4 % (needs 45 %),
  accuracy loss 0.05 % (passes). Parity: top-1 agrees on 50/50 for both;
  for the top-1 token the max abs error is 2e-5 (E1) and 4e-5 (E2).
- 2026-11-29 finding: neither model meets the throughput or VRAM criterion
  on dev; both meet the accuracy one. Throughput is capped by prefill
  (≈ 5.5k prompt tokens plus the vision encoder per sheet), which W4A16
  does not speed up. VRAM at C = 1 keeps the BF16 embeddings, vision
  tower, CUDA context and activations. The 45 % / 3.5× targets assumed a
  decode-heavy, weight-dominated workload; this workload is not that.
  Whether the gate changes is an owner decision (Milestone Report).
- 2026-11-29 decision (owner): the gate targets stay as written. P1.3 is
  recorded as **missed** on throughput (2B 1.97×, needs 3.5×) and VRAM (2B
  −25.8 %, needs 45 %) for this workload; no gate change and no
  prompt-shrinking variant. Accuracy (< 1 % loss) is still judged on
  `test` after `P1.0` acceptance.
- 2026-11-29 decision: frozen configuration for `test`: E0 = merged 2B,
  PyTorch BF16 with fla-core 0.6.0, batched (max batch 19 at C = 32); E2 =
  `build/p1.3/ckpt/qwen3.5-2b-r1-merged-w4a16` (spec recipe, the only
  W4A16 built for the gate model, phase 3 skipped), vLLM 0.33.0 Marlin,
  KV budget with the 32 MiB headroom; extract-v3, 2560 px, greedy. Same
  as measured on `dev`.
- 2026-11-29 correction: the "prefill dominates" findings above (2026-11-28
  and 2026-11-29) were an inference, not a measurement, and are wrong at
  C = 1. A least-squares fit of the C = 1 timed requests, latency =
  fixed + per-token × output tokens (R² ≥ 0.95), gives for the 2B: fixed
  1.22 / 1.00 / 1.02 s and 23.5 / 5.5 / 3.8 ms per output token (E0 / E1 /
  E2); for the 4B: fixed 1.65 / 1.39 / 1.38 s and 31.5 / 12.4 / 7.4 ms.
  At C = 1, writing the ≈ 495-token answer is 65–90 % of the time; W4A16
  speeds it up (1.45× per token on the 2B) and leaves the fixed part
  unchanged. The fixed part (client and server image handling, vision
  encoder, prefill) is about 1 s per sheet, and 1 / 1.0 s is close to
  where vLLM levels off at C = 32 (0.83–0.85 docs/s). Hypothesis, not yet
  measured: a per-sheet stage that does not overlap across requests caps
  throughput. P2.1 measures it. The owner decision to record P1.3 as
  missed does not depend on the explanation; the numbers are unchanged.
- 2026-12-04 decision: the `test` accuracy runs repeat the runs behind
  the `dev` accuracy number (E0 and E2 at C = 32, `scripts/p1_3_summary.py`)
  with the frozen flags, on the combined `test` root (540 sheets), with
  `--timed 540` so that each sheet gets exactly one scored answer
  (`scripts/test_runs_p1_3_p2_2.sh`).
- 2026-12-04 deviation: the first `test` start stopped before any request
  because the GPU-idle check counted a desktop browser's 27 MiB GPU process
  as busy. The check in `scripts/test_runs_p1_3_p2_2.sh` and
  `scripts/p2_2_serve_run.sh` now counts only processes holding >= 1 GiB.
  Nothing was scored; the measured setup is unchanged.
- 2026-12-04 question: the `test` runs of E0 and E2 at C = 32 each aborted
  twice under the rule "a truncation during timing aborts the run" (E0 at
  request 492, real page p023; E2 at request 489, real page p025). No
  result file was written, nothing was scored. The answers are not
  long but endless: the frozen student hits the 4096-token limit on p023
  and p056 also in `drawing-predict` (scored there as invalid), while the
  teacher's longest `test` answer is 2923 tokens. `dev` had no truncation,
  so the rule never fired. Continuing needs a spec change, so it waits for
  the owner. Recommended: for the accuracy runs, a truncated answer is
  scored as invalid (as in `drawing-predict`) and counted under
  "truncations", instead of aborting. Decoding and `max_tokens` stay
  frozen.
- 2026-12-05 decision (owner, in session): the truncation question of
  2026-12-04 is answered. A cut-off answer is scored as a wrong answer
  instead of stopping the run, and the number of cut-off answers is
  recorded so its size can be judged ("Failure behaviour", exception).
  Decoding and the 4096-token limit stay frozen; `dev` results are
  unchanged (no `dev` run had a cut-off answer). The P1.3 and P2.2b `test`
  runs use `--allow-truncated`.
- 2026-12-05 deviation: an automatic system update at 06:54 installed
  NVIDIA driver 580.196.07 while 580.178.04 was loaded; every CUDA call
  fails until the machine restarts (owner). The night's `test` runs ended
  at 04:21 on 580.178.04. The remaining `test` runs (E0, E2, INT8) all run
  after the restart, on one driver, so the P1.3 and P2.2b comparisons
  stay like-for-like; each artifact records its driver.
- 2026-12-05 decision: E0 and E2 scored once each on the combined `test`
  root at C = 32 (540 timed requests, `--allow-truncated`, driver
  580.196.07, `rtx3090_server`, clean tree; E0 09:10–09:41, E2 09:41–09:56,
  first try each). Critical F1: E0 0.8907 [0.865, 0.914], E2 0.8878
  [0.864, 0.911]; synthetic 0.916 / 0.913, real 0.252 / 0.234. Relative
  loss (E0 − E2) / E0 = 0.33 %: **the accuracy criterion (< 1.0 %) is met
  on `test`**. Throughput and VRAM stay missed (owner, 2026-11-29).
  Cut-off answers, all on real sheets: E0 2 (p023, p026), E2 4 (p003,
  p023, p025, p046). Artifacts `artifacts/p1.3/test/e0-torch-bf16/2b/c32/`
  and `artifacts/p1.3/test/e2-vllm-w4a16/2b/c32/`; summary
  `artifacts/test/summary.md`. E0 differs from the P1.2 `drawing-predict`
  student run (0.8924) by batching (max batch 19 vs 1); the frozen
  comparison is E0 vs E2 under the same client.
