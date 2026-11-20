# Spec P1.1 — teacher vs raw student baseline and visual-token budget

**Status:** draft 2026-11-20. Open questions Q1–Q3 below are the owner's to
decide; nothing here runs a model until they are answered and this spec is
accepted.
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

## Models

### Student (raw, no training)

Two candidates, both scored, so `P1.2` can pick by quality and by
fine-tuning memory:

| Candidate | Size | License (to verify on the pinned model card) | BF16 weights |
|---|---|---|---|
| `Qwen/Qwen3-VL-8B-Instruct` | 8B | Apache-2.0 | ≈ 17 GB |
| `Qwen/Qwen3-VL-4B-Instruct` | 4B | Apache-2.0 | ≈ 9 GB |

Pinned by Hugging Face revision hash; the license is read from that revision
and recorded in an ADR (`docs/adr/0002`, model family) before results are
published. Alternatives if a license or memory check fails: InternVL3.5-8B,
Granite Vision 4B (both to be verified the same way).

### Teacher (quality reference)

Not run on the RTX 3090; recorded with `"platform": "api:<provider>"`, never
`rtx3090_server`. Benchmark sheets are synthetic or owner-drafted, so sending
them to an API exposes no confidential data. Using teacher outputs as
**training data** (`P1.2`) additionally needs an ADR showing the provider's
terms allow it (`AGENTS.md` data rules); `P1.1` uses them only for scoring.

## Prompt, decoding and parsing (same for every model)

- One versioned prompt file, `prompts/extract-v1.txt`: the task, the
  `drawing-extraction/v1` field list, the labelling conventions (values as
  printed, units as printed, `null`/`[]` for absent, `N×` → `count`), and
  "answer with one JSON object only". Its SHA-256 is recorded in every run.
- Greedy decoding (no sampling), batch size 1, `max_new_tokens` 4096 (raised
  only by a dev decision). No constrained/grammar decoding in the raw
  baseline; it may be an ablation later.
- Parsing, fixed in code and tested: strip one surrounding Markdown code
  fence if present, then `json.loads`; anything else is an invalid
  prediction. The evaluator already scores invalid predictions as empty
  records (they lose recall, never add false positives). Raw model text is
  kept next to each parsed prediction.

## Resolution / visual-token sweep

The image's long side is resized (aspect kept, area-averaging) to
**1024, 1536, 2048, 2560 and 3307 px** (3307 = full 200 DPI A3; B-size sheets
scale accordingly), then handed to the model's own processor. The actual
visual-token count per sheet is read from the processor and reported, since
it differs per model family. Sweep on `dev` for both students; the teacher at
its provider's maximum supported resolution (recorded).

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
- Artifacts in `artifacts/p1.1/<model>/<resolution>/`: `run.json` (git
  commit, platform, GPU, driver, CUDA, torch and transformers versions, model
  id and revision, benchmark version and lock SHA-256, prompt SHA-256,
  decoding parameters, exact command), predictions, raw outputs, metrics.

## Failure behaviour

- Out-of-memory at a resolution: recorded as "does not fit" for that
  configuration (no CPU offload, which would change the engine).
- A non-deterministic rerun (same config, 10 dev sheets, different output
  text) is investigated before any result is reported.
- A teacher API error is retried at most 3 times; a sheet still failing is an
  invalid prediction and is counted, not dropped.

## Acceptance

- [ ] Q1–Q3 answered; ADR 0002 records the student family, revisions and
      licenses.
- [ ] Parser and run harness tested without a GPU (fixtures of raw outputs:
      fenced, unfenced, truncated, extra text).
- [ ] Dev sweep: both students at all five resolutions (or "does not fit"),
      with tokens, memory and metrics; quality-vs-tokens plot from the
      artifacts.
- [ ] Dev: teacher scored once at its maximum resolution.
- [ ] Decision log names the `test` configuration of each model before any
      `test` run.
- [ ] After `P1.0` acceptance: teacher and both students scored on `test`,
      reported with intervals and breakdowns; latency per `AGENTS.md` rule 1
      for the students.
- [ ] `ruff`, `mypy --strict`, `pytest` pass.

## Open questions for the owner

- **Q1 — Teacher.** (a) a large open-weights model through a hosted API
  (e.g. Qwen3-VL-235B-A22B, Apache-2.0): its outputs can later be training
  data without a terms question; (b) a commercial frontier model: probably
  stronger, but its terms must be checked before outputs train anything;
  (c) both, (b) only as a quality ceiling. Recommended: (a), optionally (c)
  if the API cost is acceptable.
- **Q2 — Student candidates.** Recommended: Qwen3-VL-8B and Qwen3-VL-4B as
  above.
- **Q3 — API budget.** One teacher pass over `dev` + `test` is 680 sheets.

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
