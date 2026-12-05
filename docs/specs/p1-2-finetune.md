# Spec P1.2 — fine-tuning the student

**Status:** accepted 2026-11-21 (owner). Student chosen by the owner (see "Owner
decisions"). Training still waits for accepted `P1.0` and `P1.1` specs (AGENTS.md).
**Parent:** [`docs/roadmap.md`](../roadmap.md) gate `P1.2`; baseline and
harness from [`p1-1-baseline.md`](p1-1-baseline.md); models from
[`ADR 0002`](../adr/0002-model-family.md).

## Problem

Train an adapter for the raw student so that, on the frozen `test` split, its
**critical F1 improves by at least +20 percentage points over the raw student
and ends within 3 % of the teacher** (roadmap gate, unchanged). Both
reference numbers are the `P1.1` `test` scores of the frozen `P1.1`
configurations, which wait for `P1.0` acceptance.

## Student (owner decision 2026-11-21)

`Qwen/Qwen3.5-4B` at revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`,
BF16, 2560 px long side (its frozen `P1.1` `test` configuration).

Why: on `dev` the raw 9B already scores 0.895 critical F1 at 2560 px, so
"+20 pp" (1.095) is unreachable for it and the gate would have to change.
The raw 4B scores 0.738, so the gate asks for ≈ 0.94, while the teacher
scores 0.964 (3 % below: ≈ 0.935). The 4B is also the one that trains
comfortably in 16-bit on 24 GB (ADR 0002 support check).

**Dev guidance only** (the gate is judged on `test`): critical F1 ≥ 0.938
and ≥ 0.935 at 2560 px on `dev`, with schema validity and absent-field FPR
no worse than the raw 4B.

## Training data

- **Source:** the synthetic generator, split `train`, seeds ≥ 1 000 000
  (`p1-0d`), seen template `iso_a3_v1` only. The generator refuses held-out
  templates for `train`; they stay unseen until `test`.
- **Labels:** the generator's records (ground truth by construction), not
  teacher outputs. The target text is the record serialized exactly as the
  `extract-v3` prompt asks (every key present, `null` where absent), so
  training and inference use one format. Teacher outputs would only add
  teacher errors on data whose truth is known. Distilling from the teacher
  on unlabeled real drawings is out of scope here.
- **Degradation:** levels 0–3 mixed as in the benchmark (each drawing
  clean and at one degraded level), plus the same resize to 2560 px used at
  inference.
- **Size:** first run 1 000 drawings (2 000 sheets); a size ablation (500,
  1 000, 2 000 drawings) on `dev` decides whether more data helps.
- **Validation inside training:** a separate fresh slice of `train` seeds
  (100 drawings) for loss curves and early stopping. `dev` is used to choose
  between a small number of finished runs, each logged in the decision log,
  never for per-step decisions.
- **Contamination guard:** before training, a check proves that no training
  seed is in the lock and that no training image hash equals a frozen sheet
  hash. Data card: provenance `synthetic`, generator version, seed ranges,
  license of the generator output.

## Method

- **16-bit LoRA** on the BF16 base (not QLoRA: unsloth advises against
  4-bit training for Qwen3.5). Language layers (attention, linear-attention
  and MLP projections) first; the vision tower frozen. One ablation with
  LoRA on the vision tower too.
- **Framework:** unsloth (already used for Qwen3.5 on this workstation) or
  plain transformers + PEFT + TRL, picked by a memory and correctness probe
  (20 steps at 2560 px). Pinned versions in an optional `train` extra.
- **Loss** on the answer tokens only (the image and prompt are masked).
- **Starting hyperparameters** (changed only through the decision log): rank
  16, alpha 16, learning rate 1e-4 cosine, 1–2 epochs, effective batch 8 by
  gradient accumulation, gradient checkpointing, seed fixed.
- **Memory:** if 2560 px does not fit for training with batch 1 and
  checkpointing, train at 2048 px and evaluate at both; recorded, not
  silent.

## Evaluation

The `P1.1` harness with one addition, `--adapter <dir>`: same prompt
`extract-v3`, same 2560 px, same greedy decoding, same evaluator `1.1.0`.
Reported per run: critical F1 with intervals, schema validity, absent-field
FPR, tolerance/fit F1, breakdown by degradation level, and on `test` by
template group (seen vs held out) and source (synthetic vs human-drafted).

## Risks

- **Template overfitting.** Training sees only `iso_a3_v1`; half of
  synthetic `test` is held-out templates (one in inches) plus the
  human-drafted slice. `dev` cannot show this, because `dev` has only the
  seen template. Mitigations: degradation and layout variety from the
  generator, a small LoRA rank, the vision tower frozen by default. Held-out
  results are reported separately on `test`, whatever they show.
- **Generator idiosyncrasies.** The adapter may learn the generator's
  habits instead of reading; the held-out and human-drafted parts of `test`
  are the check.
- **Schema drift.** An adapter could output a format the evaluator rejects;
  schema validity is a reported metric, never repaired.

## Outputs

`artifacts/p1.2/<run>/`: `train.json` (data card, seeds, image hashes, base
model revision, framework versions, hyperparameters, git commit, platform,
command), loss curves, and the `dev` evaluation as in `P1.1`. Adapter
weights are kept outside git (`build/`), identified by SHA-256 in
`train.json`; publication is `P1.4`.

## Acceptance

- [x] Spec accepted by the owner.
- [x] Training-data builder with the contamination guard, tested
      (`drawing-train-data`, `tests/test_train_data.py`).
- [x] `drawing-predict --adapter` tested without a GPU (adapter identity,
      resume key, refusal with ollama); loading a real adapter is first
      exercised by the probe.
- [x] Memory and correctness probe recorded; framework chosen.
- [x] First training run and its `dev` evaluation.
- [ ] Ablations (data size, vision LoRA) on `dev`; configuration frozen in
      the decision log before `test`.
- [x] After `P1.0` acceptance and the `P1.1` `test` runs: the adapter scored
      on `test`; gate met or not, reported either way. Met for the frozen
      2B (decision log 2026-12-05; `artifacts/test/summary.md`).
- [ ] `ruff`, `mypy --strict`, `pytest` pass.

## Owner decisions

- 2026-11-21: fine-tune `Qwen3.5-4B`; the roadmap gate stays as written.

## Out of scope

Teacher distillation on unlabeled real drawings, RL, the 9B student,
quantization and engines (`P1.3`).

## Decision log

- 2026-11-21 decision (owner): student `Qwen3.5-4B`, because the raw 9B
  (0.895 `dev`) cannot gain +20 pp; gate unchanged.
- 2026-11-21 decision: labels from the generator, not the teacher (truth is
  known by construction for synthetic sheets).
- 2026-11-21 decision: target text is the record as compact JSON (no
  spaces), same key order as the prompt layout. Fewer output tokens than
  the raw models' indented answers, and decoding dominates latency
  (`P1.1`: ≈ 37 ms per output token).
- 2026-11-21 decision: `drawing-train-data` writes the dataset under
  `build/` (images are never committed); `dataset.json` is the data card.
  Seeds: train from 1 000 000, then the `val` slice right after it. A text-
  layer failure drops that drawing and is listed in the card.
- 2026-11-21 decision: adapters are loaded unmerged with transformers'
  `load_adapter`; the resume key becomes `<revision>+adapter:<weights
  sha256>`, so a run cannot be resumed with different adapter weights.
- 2026-11-21 decision: framework, first try plain transformers + PEFT
  (`peft==0.22.0`, newest, in the `train` extra; adds accelerate and psutil,
  no change to the libraries the frozen benchmark depends on). Unsloth is
  tried only if this does not fit or is too slow. `drawing-train`: batch 1,
  gradient accumulation, gradient checkpointing, FP32 LoRA weights on the
  BF16 base, AdamW, warmup then cosine, the adapter with the lowest
  validation loss is kept.
- 2026-11-21 decision: LoRA targets: language-model attention
  (`q/k/v/o_proj`), linear attention (`in_proj_qkv`, `in_proj_z`,
  `out_proj`) and MLP; not `in_proj_a/b` (32-wide gates) or `lm_head`.
  Vision blocks only in the `--vision-lora` ablation.
- 2026-11-21 check (CPU): with the real Qwen3.5-4B chat template the
  prompt (ending in the empty think block) is an exact token prefix of the
  full conversation; loss covers the answer and `<|im_end|>`. A dev sheet at
  2560 px is 5942 tokens, 390 of them the compact answer (raw models wrote
  ≈ 900).
- 2026-11-21 deviation: first probe at 2560 px ran out of memory in the
  loss, not in the model: full-sequence logits (≈ 5.9k tokens × 248k
  vocabulary, FP32) need 5.7 GiB on top of 18.3 GiB in use. The loss now
  takes logits for the answer positions only (`logits_to_keep`); a unit
  test shows it equals the full shifted cross-entropy. Kept as
  `build/p1.2/probe-peft-2560-oom/`.
- 2026-11-21 result: memory probe (`build/p1.2/probe-peft-2560/`, 20 steps
  × 8 sheets at 2560 px, PyTorch fallback for linear attention): peak
  15.0 GiB, 125 s per optimizer step, train loss 0.098 → 0.012, val loss
  (10 sheets) 0.0139. 16-bit LoRA of the 4B fits; unsloth not needed.
- 2026-11-21 decision: `fla-core==0.6.0` in the `train` extra (Triton
  Gated DeltaNet kernels; `flash-linear-attention` itself needs
  transformers ≥ 5.6.2). 3-step probe: 41 s per step (3.0× faster), peak
  12.8 GiB, losses 0.0986 / 0.0702 / 0.0610 vs 0.0984 / 0.0692 / 0.0608
  with the fallback. `causal-conv1d` stays absent (its torch fallback is
  cheap), so transformers still prints the "fast path" warning. Run
  metadata records `fla-core` from here on.
- 2026-11-21 decision: kernel parity for evaluation. With `fla-core`
  installed, inference also uses it, while the `P1.1` raw baseline used the
  fallback. The raw 4B is therefore re-scored on `dev` at 2560 px with
  `fla-core` and compared with the `P1.1` run (critical F1 difference and
  identical-output count); the adapter is compared with that re-run.
- 2026-11-21 result: run 1 (`build/p1.2/r1/`, 250 steps, 2000 sheets, 2.97 h,
  peak 12.6 GiB) val loss 0.0030 / 0.0017 / 0.0005 / 0.00039 / 0.00039 at
  steps 50–250; best adapter from step 200.
- 2026-11-21 deviation: the first dev evaluation of run 1 is invalid. The
  backend loaded the adapter with transformers' `load_adapter`, which renamed
  the Qwen3.5 keys (dropped `language_model`), reported every LoRA weight
  MISSING as a warning and ran the base model: 161/200 outputs were
  byte-identical to the `P1.1` raw run, critical F1 0.735 vs 0.738. The
  backend now loads with `peft.PeftModel.from_pretrained` and refuses to run
  unless every saved adapter tensor is in the model bit for bit
  (`adapter_mismatches`, unit-tested). The invalid run is kept under
  `build/p1.2-superseded/` and not reported as a result.
- 2026-11-21 deviation: unattended overnight run without a Plan Brief; the
  owner asked for it directly ("run another training when the RTX is idle").
  Run 2 is the planned vision-LoRA ablation (`scripts/p1_2_run2.sh`), queued
  after the run-1 evaluation; no gate, data or hyperparameter change.
- 2026-11-22 result: run 1 on `dev` at 2560 px (adapter loaded with the
  checked PEFT path, `artifacts/p1.2/dev/qwen3.5-4b-r1/2560/`): critical F1
  0.9995 [0.9985, 1.000], schema validity 1.000, absent-field FPR 0.000;
  0 of 200 sheets with a schema error. Raw 4B with the same kernels: 0.735
  [0.684, 0.783]. Caveat: `dev` holds only the seen template `iso_a3_v1`,
  the template trained on, so this is in-distribution; generalisation to the
  held-out templates is only measured on `test`.
- 2026-11-22 result: kernel parity. Raw 4B with `fla-core`
  (`artifacts/p1.2/dev/qwen3.5-4b-raw-fla/2560/`) vs the `P1.1` run with the
  PyTorch fallback: critical F1 0.735 vs 0.738 (difference −0.003, inside
  both intervals), schema validity 0.745 vs 0.755, 161/200 outputs
  byte-identical. The kernels do not change the baseline materially.
- 2026-11-25 result: run 2, vision-LoRA ablation (`build/p1.2/r2-vision/`,
  same data and hyperparameters as run 1 plus LoRA on the vision blocks):
  4.47 h (run 1: 2.97 h), peak 13.6 GiB, val loss 0.0016 / 0.00056 /
  0.00014 / 0.00011 / 0.00011 at steps 50–250 (run 1 best 0.00039). `dev`
  at 2560 px (`artifacts/p1.2/dev/qwen3.5-4b-r2-vision/2560/`): critical F1
  1.000 [1.000, 1.000], schema validity 1.000, absent-field FPR 0.000.
- 2026-11-25 question: `dev` is saturated (run 1 0.9995, run 2 1.000; seen
  template only), so it cannot separate the configurations or the data-size
  ablation. Choosing between runs before `test` needs a harder selection
  signal that is not `test`, e.g. a `dev`-style slice of held-out-template
  drawings from fresh seeds. That would change the benchmark design, so it
  is an owner decision and a spec change first.
- 2026-11-25 result: the question above is answered by the selection set
  `p1.2-select-v1` (spec [`p1-2a-selection-set.md`](p1-2a-selection-set.md)).
  On that unseen layout run 1 scores critical F1 0.9965 and run 2 0.9961
  (CIs overlap), raw 4B 0.651. Run 1 (language-only LoRA) stays the
  reference configuration; vision LoRA brings no measurable gain.
- 2026-11-26 decision (owner): try smaller students, `Qwen/Qwen3.5-2B`
  (rev `15852e8c16360a2fea060d615a32b45270f8a8fc`) and `Qwen/Qwen3.5-0.8B`
  (rev `2fc06364715b967f1860aea9cf38778875588b17`), both Apache-2.0, same
  family as ADR 0002, with the run-1 recipe unchanged, scored on
  `p1.2-select-v1` (`scripts/p1_2_small.sh`). Exploratory: the 4B stays the
  P1.2 student until a result says otherwise and the owner agrees.
- 2026-11-26 deviation: unattended run of about 8 h started without a Plan
  Brief, because the owner asked for it directly before leaving.
- 2026-11-26 check: 2B smoke test, 1 optimizer step at 2560 px, peak
  6.8 GiB; its adapter loads (bit-exact check) and predicts one selection
  sheet.
- 2026-11-26 result: smaller students on `p1.2-select-v1` at 2560 px,
  run-1 recipe. Critical F1 [95 % CI]: 2B 0.9917 [0.985, 0.997], 0.8B
  0.9856 [0.977, 0.993] (4B run 1: 0.9965 [0.993, 0.999]); schema validity
  0.995 for both; absent-field FPR 0 / 0.0075. Training 250 steps took
  1.8 h (2B, peak 7.7 GiB) and 1.1 h (0.8B, 4.7 GiB) against 2.8 h for
  the 4B. Raw bases: 2B 0.030, 0.8B 0.020 critical F1, schema validity
  0.035 / 0.045 (mostly missing required fields; 24 of 200 0.8B outputs
  unparseable). So fine-tuning, not the base model, carries the result,
  and the 2B loses about 0.005 critical F1 against the 4B (CIs just
  overlap). Selection-set scoring runs of the fine-tuned students record
  `git_dirty: true` only because their training logs were copied into
  `artifacts/` and not yet committed when scoring started; code was clean.
- 2026-11-26 decision (owner): rule-1 latency of the fine-tuned 4B, 2B and
  0.8B (run-1 recipe) on `dev` at 2560 px (`scripts/p1_2_latency.sh`,
  `artifacts/p1.2/dev/latency/`). LoRA unmerged and fla-core installed for
  all three, so they compare like-for-like with each other; the P1.1 raw
  latency (no fast kernels, indented answers) is not like-for-like.
- 2026-11-26 result: latency, fine-tuned students (run-1 recipe) on `dev`
  at 2560 px (`artifacts/p1.2/dev/latency/`, commit `adb925e`,
  `rtx3090_server`, batch 1, concurrency 1, 20 warmup + 200 timed
  requests, max new tokens 4096, LoRA unmerged, fla-core 0.6.0, no
  truncation). Seconds per sheet p50 / p95 / p99: 4B 23.4 / 33.9 / 35.2,
  2B 17.0 / 24.5 / 25.6, 0.8B 16.1 / 23.2 / 24.5. ms per output token
  p50: 48.3 / 35.0 / 33.0. Output tokens p50 484 for all three (the
  compact JSON halves the raw 4B's 933). The 0.8B is only 6 % faster than
  the 2B with 2.5x fewer weights, so batch-1 decoding is dominated by
  per-token overhead. The fine-tuned 4B decodes slower per token than the
  raw 4B in P1.1 (31.7 ms, no adapter, no fla-core); the unmerged LoRA
  layers are the likely cause, a hypothesis to test (merged adapter) in
  `P1.3`, not yet shown.
- 2026-11-27 decision (owner, brief `p1-2-day`): data-size ablation run on
  the 2B (cheaper, and the likely final student), 500 and 2 000 drawings,
  run-1 recipe otherwise unchanged, compared on `p1.2-select-v1`
  (`scripts/p1_2_datasize.sh`). Each size gets its own training set from
  seed 1 000 000 with its 100 `val` drawings right after it (the builder's
  rule), so `val` loss differs between sizes and only the selection-set
  score is compared.
- 2026-11-27 decision (owner, brief `p1-2-day`): test merging the LoRA into
  the weights (2B and 4B): accuracy on `p1.2-select-v1` and rule-1 latency
  against the unmerged adapters.
- 2026-11-27 check (CPU): `--merge-adapter` (`drawing-predict`,
  `drawing-latency`) folds the LoRA into the BF16 weights after the
  load check, refuses when LoRA layers remain, and gets its own resume key
  (`+merged`). On the 2B run-1 adapter, all 150 merged weight matrices
  match W + (alpha / r) B A computed in FP32 to max abs error 3.0e-4
  (1.9e-3 of the matrix's largest entry, i.e. BF16 rounding).
- 2026-11-27 result: data size, 2B with 500 drawings (125 steps, 55 min,
  `artifacts/p1.2/r1-2B-n500/`): critical F1 on `p1.2-select-v1` 0.9904
  [0.982, 0.997], schema validity 1.0, absent-field FPR 0, dimensions F1
  0.965 (1 000 drawings: 0.9917 [0.985, 0.997], 0.995, 0, 0.973). Halving
  the data changes nothing measurable at this set size.
- 2026-11-27 deviation (correction): the 2026-11-26 note that the
  selection-set runs of the fine-tuned students record `git_dirty: true`
  was wrong. Their own `git_dirty` is `false` (untracked files are not
  counted); the `true` found was inside `benchmark_info`, the provenance of
  the `build/benchmarks/p1.2-select` build, made from an uncommitted tree
  on top of `cdae783` before `c7e0016`. Its sheet hashes match the lock.
- 2026-11-27 result: merged adapter, 2B run 1 (`--merge-adapter`, commit
  `a6ad403`, `rtx3090_server`). On `p1.2-select-v1`: critical F1 0.9943
  [0.990, 0.998] (unmerged 0.9917), schema validity 1.0, absent-field FPR
  0; 197 of 200 predictions byte-identical to the unmerged run. Latency on
  `dev` at 2560 px (batch 1, 20 warmup + 200 timed, max new tokens 4096,
  no truncation): seconds per sheet p50 / p95 / p99 10.6 / 15.0 / 15.7
  (unmerged 17.0 / 24.5 / 25.6); ms per output token p50 21.7 (unmerged
  35.0). Merging removes the per-token LoRA overhead and makes the
  fine-tuned 2B 38 % faster with no measurable accuracy change.
- 2026-11-27 result: merged adapter, 4B run 1 (same setup as the 2B). On
  `p1.2-select-v1`: critical F1 0.9957 [0.992, 0.999] (unmerged 0.9965),
  schema validity 1.0, absent-field FPR 0; 195 of 200 predictions
  byte-identical to the unmerged run. Latency on `dev` (commit `7b259ad`):
  seconds per sheet p50 / p95 / p99 14.7 / 20.8 / 21.7 (unmerged 23.4 /
  33.9 / 35.2); ms per output token p50 30.1 (unmerged 48.3; raw 4B in
  P1.1 31.7). Merged, the 4B is 37 % faster and the merged 2B is 28 %
  faster than the merged 4B for 0.0014 less critical F1 (CIs overlap).
- 2026-11-27 result: data size, 2B with 2 000 drawings (500 steps, 3.6 h,
  peak 7.5 GiB, `artifacts/p1.2/r1-2B-n2000/`, no failed drawings):
  critical F1 on `p1.2-select-v1` 0.9939 [0.988, 0.999], schema validity
  1.0, absent-field FPR 0, dimensions F1 0.984. Size series 500 / 1 000 /
  2 000 drawings: 0.9904 / 0.9917 / 0.9939, dimensions F1 0.965 / 0.973 /
  0.984. A small upward trend, every CI overlapping: more synthetic data
  of the seen layout gives at most a few thousandths here.
- 2026-11-28 decision (owner): the P1.2 student is now `Qwen/Qwen3.5-2B`
  (rev `15852e8c16360a2fea060d615a32b45270f8a8fc`, BF16, 2560 px) with the
  run-1 adapter (`build/p1.2/r1-2B/adapter`, 1 000 drawings) merged into
  the weights (`--merge-adapter`). Frozen as the `test` configuration of
  P1.2. The 4B run 1 (merged) stays as the comparison. Why: same critical F1
  on `p1.2-select-v1` within CIs (0.9943 vs 0.9957) and 28 % lower p50
  latency (10.6 vs 14.7 s per sheet). Consequences: the gate's "raw
  student" is now the raw 2B, which needs its own frozen P1.1 `test`
  configuration (2560 px, `extract-v3`, as the 4B), and the report states
  the gain against the raw 4B too, since the raw 2B mostly fails on format
  (schema validity 0.035 on the selection set). The roadmap's P1.1 text
  names a "3B/7B class" raw student; the 2B is below it, which is noted
  here and in the final report rather than changing the roadmap.
- 2026-11-28 decision: the frozen student and the raw 2B scored on `dev` at
  2560 px (`scripts/p1_2_student_dev.sh`) for the dev guidance and the
  P1.1 record; the 500 / 2 000-drawing training sets deleted (owner), they
  rebuild from their seeds.
- 2026-11-28 result: frozen student on `dev` at 2560 px
  (`artifacts/p1.2/dev/qwen3.5-2b-r1-merged/2560`, commit `96d1f9c`):
  critical F1 0.9938 [0.985, 1.000], schema validity 0.995, absent-field
  FPR 0, tolerance/fit F1 0.992. Raw 2B (`artifacts/p1.1/dev/qwen3.5-2b/2560`,
  commit `0f2773a`): 0.074 [0.037, 0.119], schema validity 0.070 (5 of 200
  unparseable), FPR 0.015. Dev guidance met: +92 pp over the raw 2B,
  +25.6 pp over the raw 4B (0.738), above the teacher (0.964); schema
  validity and FPR better than both raw students. Gate still judged on
  `test`.
- 2026-12-04 correction: the window brief says the frozen 2B is timed per
  rule 1 on `test`. This spec does not ask for it (its latency is measured
  on `dev`, `artifacts/p1.2/dev/latency/`), so tonight's `test` run is
  accuracy only. The P1.1 latency item concerns the P1.1 students.
- 2026-12-04 decision: frozen 2B student (run-1 LoRA merged, adapter hashes
  checked against the `dev` run) scored once on the combined `test` root
  (540 sheets, 20:53–22:45; 536 parsed, 4 unparseable, 0 failed; evaluator
  1.2.0): critical F1 0.892 [0.867, 0.916]; synthetic (480) 0.916
  [0.893, 0.937], real (60) 0.282 [0.191, 0.379]; schema valid 0.957,
  absent-field FPR 0.033. Artifacts
  `artifacts/p1.2/test/qwen3.5-2b-r1-merged/2560/`. The gate verdict waits
  for the raw 2B run.
- 2026-12-05 decision: **gate P1.2 met on `test`** for the frozen 2B
  student (combined root, 540 sheets, evaluator 1.2.0, each configuration
  scored once). Critical F1: student 0.892, raw 2B 0.040 (gain +85.3 pp,
  needs +20), teacher 0.904 (student / teacher 0.987, needs >= 0.97).
  Reported separately, as the spec asks: on the 60 real sheets the student
  scores 0.282 against the teacher's 0.484 (0.58 of the teacher) and the
  raw 2B's 0.016; on the 480 synthetic sheets 0.916 against 0.919. The
  gate is defined on the whole `test` split, so it is met; the real-sheet
  gap is the main weakness. The gain over the raw 4B (the comparison)
  waits for its `test` run (`dx-p1.1-test-students`). Summary:
  `scripts/test_summary.py` -> `artifacts/test/`.
- 2026-12-05 decision (owner, window 2026-12-05): the fine-tuned 4B runs on
  `test` merged (`--merge-adapter`), as frozen on 2026-11-28, although its
  `dev` score was measured unmerged. Merged and unmerged are not bit-exact
  (195 of 200 selection-set answers byte-identical; critical F1 0.9957 vs
  0.9965); the report notes it. Adapter hashes `bb863176…` and `78a751a5…`
  equal to the `dev` run's. Script `scripts/test_runs_4b.sh` (fine-tuned 4B,
  then the raw 4B with its P1.1 `dev` command plus `--split test
  --allow-test`); both with `fla-core` 0.6.0 installed, as the raw 2B and
  the student on `test` (raw 4B with and without it on `dev`: critical F1
  0.735 vs 0.738, 2026-11-22).
- 2026-12-05 decision: fine-tuned 4B (run 1, merged) scored once on the
  combined `test` root (540 sheets, 10:44–13:21, 537 parsed, 3 invalid,
  all 3 cut off at 4096 tokens on real sheets; evaluator 1.2.0): critical
  F1 0.913 [0.891, 0.937]; synthetic (480) 0.933 [0.911, 0.951], real
  (60) 0.350 [0.225, 0.475]; schema valid 0.952 (real 0.600), absent-field
  FPR 0.025. Artifacts `artifacts/p1.2/test/qwen3.5-4b-r1-merged/2560/`.
  The 4B comparison promised on 2026-11-28 (no threshold), against the raw
  4B (0.659, P1.1 decision log): fine-tuning gains +25.5 pp on the 4B; the
  frozen 2B student is +23.4 pp over the raw 4B (dev: +25.6 pp) and 2.1 pp
  below the fine-tuned 4B (intervals overlap). On the 60 real sheets the
  order is reversed: raw 4B 0.404, fine-tuned 4B 0.350, frozen 2B 0.282
  (teacher 0.484). The intervals overlap, so this does not show that
  fine-tuning hurts on real drawings. It does show that it does not help
  there. Schema validity on real sheets falls from 0.850 (raw 4B) to 0.600
  (fine-tuned 4B).
- 2026-12-05 deviation: the fine-tuned 4B `test` run records `git_dirty:
  true`. `scripts/test_summary.py` had rewritten `artifacts/test/summary.*`
  (generated, tracked) ten seconds before the run started. Code and locks
  were those of `2a54099`; `git diff 2a54099 b5406e9` outside `artifacts/`
  and `docs/` is empty. The run is kept and not repeated (scoring it twice
  would need the owner). From now on the summary is regenerated only when
  no `test` run is about to start.
