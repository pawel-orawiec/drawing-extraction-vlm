# Spec P1.1 — teacher vs raw student baseline and visual-token budget

**Status:** accepted 2026-11-21 (owner); all acceptance boxes met 2026-12-05 (teacher and raw 2B, 4B, 9B scored on `test`).
**Parent:** [`docs/roadmap.md`](../roadmap.md) gate `P1.1`; benchmark and
evaluator from [`p1-0-eval-benchmark.md`](p1-0-eval-benchmark.md).

## Problem

Before fine-tuning (`P1.2`) we need two reference points on the same frozen
benchmark: how good a large **teacher** model is, and how good the **raw
student** (open weights, 3B/7B class, plain PyTorch BF16 on the RTX 3090) is
before any training. `P1.2` is judged against both (+20 pp critical F1 over
the raw student, within 3 % of the teacher). We also need quality as a
function of input resolution, i.e. number of visual tokens, because
resolution drives latency and memory in `P1.3` and `P2.x`.

## Inputs and the test-split rule

- Benchmark `p1.0-synthetic-v1` (`dev` 200 sheets, `test` 480 sheets), built
  with `drawing-build-benchmark`; models read `sheet.png` only (degraded
  sheets have no PDF text layer, and a text layer would bypass vision).
- **All development on `dev`:** prompt wording, parsing, resolution choice,
  decoding limits. Every such choice is written in the decision log below
  before `test` is scored.
- **`test` is scored once per frozen configuration**, and only after `P1.0`
  is accepted (human-drafted slice included), so the reported baseline covers
  the whole benchmark. A configuration change after a `test` score is a new
  configuration, reported as such, never a replacement.

## Models (decided 2026-11-20)

Local models found on the workstation (2026-11-20): ollama `qwen3.6:27b`
(Q4_K_M, vision, Apache-2.0), `qwen3.5:9b`, `qwen3.5-27b-ud`,
`qwen3.5:35b-a3b`, Gemma 4 variants, `qwen3-vl:8b`; Hugging Face cache
`unsloth/Qwen3.5-9B` (BF16). Every model below is pinned by revision or
digest, and its license is read from that revision and recorded in ADR 0002
(model family) before results are published.

### Student (raw, no training): newest small family

The student must run in plain PyTorch BF16 on the 24 GB card (this gate),
be fine-tuned (`P1.2`) and be compared BF16 vs W4A16 (`P1.3`), so it is
≤ ~9B.

| Candidate | Revision (pinned) | License (model card) | BF16 weights | Note |
|---|---|---|---|---|
| `Qwen/Qwen3.5-9B` | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` | apache-2.0 | 19.3 GB | tight at high resolution |
| `Qwen/Qwen3.5-4B` | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` | apache-2.0 | 9.3 GB | cheapest to fine-tune |

Official `Qwen/` repos, not re-uploads (the cached `unsloth/Qwen3.5-9B` is
not used). Both are `image-text-to-text`; the processor (patch 16, merge 2,
i.e. 32 × 32 px per visual token) allows up to 16.7 Mpx, above the full A3
image (7.7 Mpx), so the harness resolution is what the model sees.
Engine: `torch 2.10.0+cu128`, `transformers 5.5.0`, SDPA attention, optional
`gpu` extra (`uv run --extra gpu ...`); benchmark libraries (numpy, Pillow,
pypdfium2, reportlab) are unchanged in `uv.lock`, so frozen hashes hold.

Qwen3.5 uses hybrid linear attention; support in the fine-tuning stack and
in vLLM / TensorRT-LLM W4A16 is checked before `P1.2` picks one.

### Teacher (quality reference): newest large model, local

- **`Qwen3.8-27B`**, 4-bit quantized: ollama `qwen3.8:27b`, digest
  `aaee06c39dcf…`, 27.3B, Q4_K_M, capabilities include vision, license
  Apache (ollama 0.40.16, llama.cpp runner),
  run on the RTX 3090 (`"platform": "rtx3090_server"`, engine and
  quantization recorded). Not a PyTorch BF16 run; its score is "teacher at
  Q4", not the BF16 model's score.
- Fallback and second reference: `qwen3.6:27b` (already local).
- Thinking mode off, temperature 0; the exact ollama options are recorded.
- Local and open-weight: no API cost, no data leaves the machine, and no
  terms-of-use question if teacher outputs later become training data
  (license still recorded in the ADR).

## Prompt, decoding and parsing (same for every model)

- One versioned prompt file,
  `src/drawing_extraction/baseline/prompts/extract-v3.txt` (v1, v2 kept): the task, the
  `drawing-extraction/v1` field list, the labelling conventions (values as
  printed, units as printed, `null`/`[]` for absent, `N×` → `count`), and
  "answer with one JSON object only". Its SHA-256 is recorded in every run.
- Greedy decoding (no sampling), batch size 1, `max_new_tokens` 4096 (raised
  only by a dev decision). No constrained/grammar decoding in the raw
  baseline; it may be an ablation later.
- Parsing, fixed in code and tested (`baseline/parse.py`): drop one leading
  `<think>…</think>` block, strip one surrounding Markdown code fence if
  present, then `json.loads`; the result must be an object; anything else is an invalid
  prediction. The evaluator already scores invalid predictions as empty
  records (they lose recall, never add false positives). Raw model text is
  kept next to each parsed prediction.

## Resolution / visual-token sweep

The image's long side is resized (aspect kept, area-averaging) to
**1024, 1536, 2048, 2560 and 3307 px** (3307 = full 200 DPI A3; B-size sheets
scale accordingly), then handed to the model's own processor. The actual
visual-token count per sheet is read from the processor and reported, since
it differs per model family. Sweep on `dev` for every student candidate; the teacher at full
resolution (or the largest that fits, recorded).

## Measurements and outputs

Per (model, revision, resolution) configuration:

- Evaluator `1.1.0` report: critical F1 (headline), tolerance/fit exact
  match, schema validity rate, false-positive rate on absent fields, with
  cluster-bootstrap 95 % intervals and breakdowns by template group and
  degradation level.
- Mean visual and output tokens; peak GPU memory
  (`torch.cuda.max_memory_allocated`).
- Latency per sheet, measured per `AGENTS.md` rule 1 in a separate timing
  run: ≥ 20 warmup requests, ≥ 200 timed requests (dev sheets cycled),
  `torch.cuda.synchronize()` at boundaries, p50/p95/p99, batch 1. Without
  that run no latency is reported.
- Artifacts in `artifacts/p1.1/<split>/<model>/<resolution>/`: `run.json` (git
  commit, platform, GPU, driver, CUDA, torch and transformers versions, model
  id and revision, benchmark version and lock SHA-256, prompt SHA-256,
  decoding parameters, exact command), predictions, raw outputs, metrics.

## Harness (`drawing-predict`)

`drawing-predict --benchmark B --split dev --backend ollama --model M
--long-side N --output artifacts/p1.1/<model>/<N>` writes `run.json`
(harness version, prompt hash, backend identity incl. model digest, license
line, quantization, engine version, platform from `nvidia-smi`, git commit,
command), `raw/<id>.txt` for every sheet, `predictions/<id>.json` when
parsing succeeds, and `sheets.jsonl` (status, prompt/output tokens,
truncation, wall seconds — informational, not a latency benchmark).
`--resume` continues an interrupted run only with identical benchmark,
split, resolution, prompt and model. `--split test` is refused without
`--allow-test`. `--backend transformers --model Qwen/Qwen3.5-9B --revision <sha>` runs a
student in BF16 and also records visual-token count, image grid and peak GPU
memory per sheet; out-of-memory is reported as a failed sheet.

`drawing-latency --benchmark B --model M --revision R --long-side N --output
artifacts/p1.1/dev/latency/<model>-<N>.json` is the rule-1 timing run for a
student: ≥ 20 warmup and ≥ 200 timed requests over cycled `dev` sheets,
batch 1, `generate` only (synchronized at both ends), nearest-rank
p50/p95/p99 of seconds per sheet and of ms per output token. Any error
aborts the run; an existing result file is never overwritten.

## Failure behaviour

- Out-of-memory at a resolution: recorded as "does not fit" for that
  configuration (no CPU offload, which would change the engine).
- A non-deterministic rerun (same config, 10 dev sheets, different output
  text) is investigated before any result is reported.
- A teacher run error (timeout, crash) is retried at most 3 times; a sheet
  still failing is an invalid prediction and is counted, not dropped.

## Acceptance

- [x] Q1–Q3 answered.
- [x] ADR 0002 records the student family, revisions and licenses
      ([`0002-model-family.md`](../adr/0002-model-family.md)).
- [x] Parser and run harness tested without a GPU (fixtures of raw outputs:
      fenced, unfenced, truncated, extra text; fake ollama server; oracle
      answers score 1.0; failures counted, not dropped; resume; `test`
      refused without `--allow-test`). `drawing-predict` reads real model
      metadata from the local ollama (no inference run yet).
- [x] Dev sweep: every student candidate at all five resolutions (or "does not fit"),
      with tokens, memory and metrics; quality-vs-tokens plot from the
      artifacts ([`summary.md`](../../artifacts/p1.1/dev/summary.md),
      [`quality_vs_tokens.svg`](../../artifacts/p1.1/dev/quality_vs_tokens.svg),
      generated by `scripts/p1_1_summary.py`). Every configuration fits.
- [x] Dev: teacher scored once at the full 3307 px resolution (or its largest that fits;
      ollama's image cap makes it ≈ 2450 px, see decision log).
- [x] Decision log names the `test` configuration of each model before any
      `test` run.
- [x] After `P1.0` acceptance: teacher and the chosen students scored on `test`,
      reported with intervals and breakdowns; latency per `AGENTS.md` rule 1
      for the students. (2026-12-05: teacher, raw 2B, 4B and 9B scored,
      `artifacts/test/summary.md`; latency met by the `dev` runs, owner.)
- [x] `ruff`, `mypy --strict`, `pytest` pass (2026-12-05: 457 passed, 1 skipped).

## Dev results (2026-11-21)

From `artifacts/p1.1/dev/summary.md` (200 `dev` sheets per run, prompt
`extract-v3`, evaluator `1.1.0`, `rtx3090_server`, commit `12ab738`, clean
tree, no errors or truncation in any run). Critical F1 with cluster-bootstrap
95 % intervals:

| model | 1024 | 1536 | 2048 | 2560 | 3307 |
|---|---|---|---|---|---|
| Qwen3.5-9B BF16 | 0.806 | 0.845 | 0.880 | 0.895 [0.869, 0.921] | 0.900 [0.875, 0.925] |
| Qwen3.5-4B BF16 | 0.456 | 0.656 | 0.698 | 0.738 | 0.745 |
| Qwen3.8-27B Q4 (teacher) | | | | | 0.964 [0.950, 0.976] |

Visual tokens 736 / 1632 / 2880 / 4560 / 7519; peak memory 18.5–20.4 GB
(9B) and 9.2–11.1 GB (4B). Readings, all on `dev` only and not yet
confirmed on `test`:

- Quality saturates around 2560 px: 9B gains +0.005 F1 from 2560 to 3307 px
  for +65 % visual tokens; the intervals overlap from 2048 px up.
- The 9B student beats the 4B at every resolution; the 4B's main loss is
  schema validity (49–79 % vs 93–99 %).
- Teacher–student gap at the best student resolution: ≈ 0.064 critical F1,
  with non-overlapping intervals. This is the gap `P1.2` has to close.
- Remaining student errors are reading errors (surface roughness given as a
  GD&T characteristic, prefixed nominals), not prompt ambiguity.
- Wall seconds per sheet (≈ 29–37 s students, ≈ 14 s teacher) are
  informational only; no latency is claimed before the rule-1 timing run.

## Owner decisions

- **Q1 teacher / Q2 students** (2026-11-20): newest models; the 27B is the
  teacher (Qwen3.8-27B Q4 local, `qwen3.6:27b` fallback); students
  Qwen3.5-9B and Qwen3.5-4B. Roadmap gates unchanged.
- **Q3 API budget:** not needed (teacher is local).

## Out of scope

Fine-tuning (`P1.2`), vLLM / TensorRT-LLM and quantization (`P1.3`),
constrained decoding, multi-page documents, tiling strategies beyond the
model's own processor.

## Decision log

- 2026-11-20 decision: `test` is scored only after `P1.0` acceptance, once per
  frozen configuration (protects the test split; the baseline then covers the
  human-drafted slice too).
- 2026-11-20 decision: resolution sweep by long side in pixels, visual tokens
  measured, because token counts are not comparable across model families.
- 2026-11-20 decision: student candidates widened to Qwen3.5-9B / 4B plus
  Qwen3-VL-8B (superseded by the next entry; owner asked about newer models; Qwen3.6 / 3.8 open weights
  are 27B+ and do not fit BF16 on 24 GB).
- 2026-11-20 decision (owner): newest models only; Qwen3-VL dropped. Teacher
  Qwen3.8-27B Q4 run locally; students Qwen3.5-9B / 4B in BF16 (gates need
  a BF16-runnable, fine-tunable student on 24 GB).
- 2026-11-20 deviation: `qwen3.8:27b` needs a newer ollama than the installed
  0.30.7; the owner updates ollama (needs root). `qwen3.6:27b` is local
  meanwhile.
- 2026-11-20 decision: parser also drops one leading `<think>` block, since
  Qwen3.x can emit one even with thinking requested off; nothing else is
  repaired.
- 2026-11-20 decision: students pinned to the official `Qwen/` revisions above
  (Apache-2.0 on the model card at those revisions); teacher digest recorded.
- 2026-11-20 decision: GPU packages are an optional `gpu` extra so the default
  quality gates stay CPU-only.
- 2026-11-20 deviation: models load on CPU and move to the GPU instead of
  `device_map="cuda"`, which needs the extra `accelerate` package.
- 2026-11-20 smoke test (owner-approved exception, not used for decisions):
  2 dev sheets × 3 models at 2048 px. All parse; 2880 visual tokens; peak GPU
  memory 9.8 GB (4B) / 19.0 GB (9B); teacher valid with critical 5/5 on both
  sheets; both students omit null keys (e.g. `thread_designation`), so their
  answers are schema-invalid and score as empty — a raw-baseline finding,
  left as is until dev prompt development.
- 2026-11-20 deviation (owner): dev runs start without the HQ plan brief, on
  the owner's explicit instruction ("do not make plans now, proceed with dev
  runs"). Scope unchanged: `dev` only.
- 2026-11-20 decision: prompt `extract-v2` (one targeted change: every
  dimension key present, with an example). On the first 20 dev sheets at
  2048 px, schema-valid answers rose from 0 (v1, 2-sheet smoke) to 14/20 (9B)
  and 11/20 (4B); the remaining invalid answers are reading errors (thread
  nominal "M4" for "4", datum letter as material condition). Prompt work
  stops here to avoid fitting the prompt to dev (superseded below).
- 2026-11-20 decision: dev sweep run by `scripts/p1_1_dev_sweep.sh`
  (teacher at 3307 px, then both students at 2048, 1024, 1536, 2560, 3307),
  artifacts in `artifacts/p1.1/dev/<model>/<long side>/`.
- 2026-11-20 finding: the ollama/llama.cpp runner caps image size. At
  3307 px the teacher's prompt is 4973 tokens (≈ 4100 visual tokens, about
  a 2450 px long side), versus 3739 tokens at 2048 px; so the teacher's
  "3307" run is its largest image that fits, not full resolution. Reported
  with its token count, as the spec allows.
- 2026-11-20 decision: prompt `extract-v3`. The full dev teacher run with v2
  (kept in git-ignored `build/p1.1-superseded/prompt-v2/`) had schema
  validity 0.635, critical precision 0.98, recall 0.60, F1 0.74; all 77 schema
  errors were a dimension `nominal` with its prefix ("M8", "M5x0.8", "R2"),
  because v2 never said that `nominal` is the bare number (thread: major
  diameter). v3 adds exactly that rule. This is a statement of the labelling
  convention, not a fit to dev; the sweep restarts from scratch with v3 for
  every model.
- 2026-11-21 decision: dev sweep complete (11 runs, 08:43). Summary and plot
  are generated from the artifacts by `scripts/p1_1_summary.py`; artifacts
  keep raw outputs, predictions, per-sheet logs and metrics (no images).
- 2026-11-21 decision (owner): `test` configuration fixed before any `test`
  run: prompt `extract-v3`, students Qwen3.5-9B and Qwen3.5-4B (pinned
  revisions) at 2560 px, teacher `qwen3.8:27b` at 3307 px requested (its
  largest, ≈ 2450 px after ollama's cap). Chosen on `dev` only; the `test`
  run still waits for `P1.0` acceptance.
- 2026-11-21 decision: repeatability check per "Failure behaviour": the
  first 10 `dev` sheets rerun for the teacher (3307) and both students
  (2560) gave byte-identical raw outputs to the sweep (30/30).
- 2026-11-21 decision: latency for the `test` configuration of the 9B
  (2560 px) by `drawing-latency`; run metadata now records whether the
  linear-attention fast kernels are installed. The sweep and the latency
  run use transformers' PyTorch fallback (they are not), so this latency is
  the unoptimized PyTorch BF16 baseline, not an engine number.
- 2026-11-21 result: latency, Qwen3.5-9B BF16 at 2560 px
  (`artifacts/p1.1/dev/latency/qwen3.5-9b-2560.json`, commit `8a1cd5a`,
  `rtx3090_server`, batch 1, concurrency 1, 20 warmup + 200 timed `dev`
  requests, linear-attention fast kernels not installed): seconds per sheet
  p50 34.3, p95 49.1, p99 52.3; ms per output token p50 37.2, p95 39.9,
  p99 42.0; output tokens p50 921. Time is dominated by decoding the
  ≈ 900-token answer.
- 2026-11-21 decision: the 4B gets the same latency run, since it is the
  `P1.2` student.
- 2026-11-21 decision (owner): spec accepted; the gate stays open until the `test` runs.
- 2026-11-21 result: latency, Qwen3.5-4B BF16 at 2560 px
  (`artifacts/p1.1/dev/latency/qwen3.5-4b-2560.json`, commit `4c38aec`,
  same setup as the 9B): seconds per sheet p50 29.4, p95 42.6, p99 46.3;
  ms per output token p50 31.7, p95 32.8, p99 33.5. The 4B decodes only
  ≈ 15 % faster per token than the 9B (37.2 ms) despite half the weights,
  so batch-1 decoding here is dominated by per-token overhead (Python /
  kernel launches, PyTorch linear-attention fallback), not by memory
  bandwidth. A hypothesis for `P1.3` / `P2.1` profiling, not yet shown.
- 2026-12-04 decision (window 2026-12-04, P1.0 accepted): `test` is the
  combined root `p1.0-synthetic-v1+p1.0-human-v1` (540 sheets, built with
  `drawing-build-benchmark --lock … --lock …`). Each frozen configuration
  runs once with its `dev` command, `--split test --allow-test` and that
  root. Tonight: the teacher (ollama 0.40.16, `qwen3.8:27b` digest
  `aaee06c3…`, the same as on `dev`) and the raw 2B (the P1.2 gate's
  reference). The raw 9B and 4B follow in a later window.
- 2026-12-04 decision: teacher scored once on the combined `test` root
  (540 sheets, 18:32–20:48, 540 parsed, 0 failed; evaluator 1.2.0):
  critical F1 0.904 [0.887, 0.921]; synthetic (480) 0.919 [0.903, 0.934],
  real (60) 0.484 [0.349, 0.603]; schema valid 0.956, absent-field FPR
  0.027. Artifacts `artifacts/p1.1/test/qwen3.8-27b-q4/3307/`. Reported as
  measured; nothing changes because of it (frozen `test`).
- 2026-12-05 decision: raw Qwen3.5-2B scored once on the combined `test`
  root (540 sheets, 00:13–04:21; 499 parsed, 41 unparseable, 41 truncated
  at 4096 tokens; evaluator 1.2.0): critical F1 0.040 [0.023, 0.057];
  synthetic (480) 0.041, real (60) 0.016; schema valid 0.050, absent-field
  FPR 0.012. Artifacts `artifacts/p1.1/test/qwen3.5-2b/2560/`. The raw 9B
  and 4B wait for `dx-p1.1-test-students`.

- 2026-12-05 decision (window 2026-12-05): raw Qwen3.5-4B scored once on
  the combined `test` root with its `dev` command plus `--split test
  --allow-test` (540 sheets, 13:21–17:56, 540 parsed, 0 truncated;
  `fla-core` 0.6.0 installed, as for the raw 2B; driver 580.196.07;
  evaluator 1.2.0): critical F1 0.659 [0.625, 0.690]; synthetic (480)
  0.671 [0.637, 0.702], real (60) 0.404 [0.313, 0.503]; schema valid
  0.772 (real 0.850), absent-field FPR 0.059. Artifacts
  `artifacts/p1.1/test/qwen3.5-4b/2560/`. On the real sheets it is the
  second best setup after the teacher (0.484). The acceptance box stays
  open: the raw 9B has no `test` score yet, and the students' latency
  question is the owner's.
- 2026-12-05 decision (owner): the acceptance box's "latency per
  `AGENTS.md` rule 1 for the students" is met by the existing `dev`
  latency runs (`artifacts/p1.1/dev/latency/`, raw 9B and 4B at 2560 px,
  20 warmup + 200 timed, synchronised). They time the frozen `test`
  configuration, as planned on 2026-11-21; no `test` latency run.
- 2026-12-05 decision (owner): the raw Qwen3.5-9B (rev `c2022362…`,
  2560 px, `extract-v3`) is scored once on the combined `test` root with
  its `dev` command plus `--split test --allow-test`
  (`scripts/test_runs_4b.sh raw-9b`, window `window-2026-12-05-evening`),
  with `fla-core` 0.6.0 installed, as for the raw 2B and 4B. Its score
  closes this spec's last acceptance box.
- 2026-12-05 result: raw Qwen3.5-9B on `test`, run once (17:29–22:19 UTC,
  commit `9bdf7ea`, clean tree, `rtx3090_server`, driver 580.196.07,
  evaluator 1.2.0; 539 parsed, 1 unparseable, 1 cut off on a real sheet;
  median 30.2 s per sheet, peak 19.1 GiB): critical F1 0.841 [0.820,
  0.860]; synthetic (480) 0.855 [0.837, 0.874], real (60) 0.511 [0.410,
  0.629]; schema valid 0.933 (real 0.800), absent-field FPR 0.060.
  Artifacts `artifacts/p1.1/test/qwen3.5-9b/2560/`. It is the best setup on
  the real sheets, above the teacher (0.484; intervals overlap), and
  4.4 points below its `dev` score (0.895) on the generated ones. With it
  every acceptance box of this spec but the quality gates is met; the
  quality gates pass at this commit.
