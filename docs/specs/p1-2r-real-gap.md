# Spec P1.2r — the real-drawing gap

**Status:** accepted 2026-12-05 (owner; plan "dx-real-gap", all four
questions answered with the recommended option).

## Problem

On the combined `test` root (2026-12-05) the fine-tuned students match the
teacher on the 480 generated sheets (2B 0.916, 4B 0.933, teacher 0.919
critical F1) but not on the 60 real ones (2B 0.282, 4B 0.350, teacher 0.484),
where the raw 4B scores 0.404. Schema validity on real sheets is 0.600 for
the fine-tuned 4B against 0.850 for the raw 4B. Fine-tuning on generated
sheets did not carry over to real drawings.

The work was prompted by `test` results. To keep `test` clean:

- Nothing in this spec reads `test` sheets, `test` predictions, `test`
  per-sheet rows or `test` errors again. Only the published aggregate
  numbers above are known.
- Every choice is made on `dev`.
- A new student is scored on `test` once, as a new frozen configuration,
  next to the current one; the report states that the motivation came from
  `test`.

## Phase 1 — diagnosis on the real `dev` sheets

**Input.** The 20 real `dev` sheets of `p1.0-human-v1`, built alone from
the frozen lock (`drawing-build-benchmark --lock
benchmarks/frozen/p1.0-human-v1.lock.json --split dev --output
build/benchmarks/p1.0-human-dev`; every hash checked).

**Setups**, each at its frozen configuration, run with `drawing-predict
--split dev` on that root (`scripts/p1_2r_dev_real.sh`):

| Name | Configuration |
|---|---|
| `teacher` | ollama `qwen3.8:27b` (digest `aaee06c3…`), 3307 px |
| `raw-2b` | Qwen3.5-2B rev `15852e8c…`, 2560 px |
| `student-2b` | the same + `build/p1.2/r1-2B/adapter`, merged |
| `raw-4b` | Qwen3.5-4B rev `851bf6e8…`, 2560 px |
| `student-4b` | the same + `build/p1.2/r1/adapter`, merged |
| `raw-9b` | Qwen3.5-9B rev `c2022362…`, 2560 px (added 2026-12-05) |

Output: `artifacts/p1.2r/dev-real/<name>/`.

**Analysis** (`scripts/p1_2r_diagnosis.py`, from the saved runs only) writes
`artifacts/p1.2r/dev-real/diagnosis.{md,json}`:

1. Per setup: critical F1 with its interval, schema validity, cut-off
   answers, output tokens.
2. Where the loss comes from: invalid answers (each scores as an empty
   record) against wrong or missing items in valid answers. The critical F1
   on the valid answers only is reported as a diagnostic, never as a score.
3. Invalid answers grouped by the parser's or schema's error.
4. Per field (dimensions, toleranced dimensions, GD&T, datums, surface
   texture, parts list, title block): precision, recall, F1.
5. Sheets with and without a text layer.
6. Ten example misses or wrong items of the fine-tuned students, with
   the label and the prediction side by side.

With 20 sheets the intervals are wide (about ±0.15). Phase 1 looks for
patterns, not a verdict.

## Phases 2–4

Written into this spec when they start (brief `dx-real-gap`): a second
real source for `dev` only (licence shown to the owner before any
download); two candidates trained on generated sheets only, (a) more varied
generated drawings and (b) lighter fine-tuning; one frozen candidate scored
once on `test`.

## Constraints

- Training data stays generated (spec P1.0f, "Terms"). No real drawing,
  no real label, no GPT or Neon output in training.
- No change to the schema, evaluator, answer keys, locks or gates.
- Decoding, prompt (`extract-v3`) and the 4096-token limit unchanged.

## Failure behaviour

- A setup that crashes is resumed once with the same command; a second
  failure is recorded and the analysis runs without it.
- If the diagnosis shows no clear pattern, that is the result; phase 3
  still runs, as approved, but the report says the candidates were not
  chosen from a diagnosed cause.

## Acceptance

- [ ] Phase 1: six setups scored on the 20 real `dev` sheets; diagnosis
      written; decision log names what it shows.
- [ ] Phase 2: second real `dev` source, licence approved by the owner,
      screened, labelled, frozen.
- [ ] Phase 3: candidates (a) and (b) trained and scored on `dev`; one frozen.
- [ ] Phase 4: the frozen candidate scored once on `test`.
- [ ] `ruff`, `mypy --strict`, `pytest` pass.

## Decision log

- 2026-12-05 decision (owner): plan `dx-real-gap` approved with all four
  recommended answers: diagnose now, search a second real source for
  `dev`, try both candidates, score the chosen one once on `test`.
- 2026-12-05 decision: phase 1 uses a root built from the human lock alone,
  so `drawing-predict` runs only the 20 real `dev` sheets; the frozen
  `dev` results on `p1.0-synthetic-v1` are unchanged.
- 2026-12-05 question (phase 2, source search; nothing downloaded): four
  candidates read. (1) MechAtlas (Hugging Face `XUXU666/MechAtlas`):
  CC BY 4.0, 49,662 PDF + 600 dpi PNG mechanical drawings "manually created
  by professional CAD engineers" and "used in real-world industrial
  production"; gated (manual approval, login, affiliation, research
  purpose); no company, date, rights statement or redaction note on the
  card. (2) Zenodo `10.5281/zenodo.22307743` (2D drawing collection, CC BY
  4.0, 2026-09-04): files restricted, contents not visible. (3) Hugging
  Face `jcrzd/engineering-drawings-as1100` (CC BY 4.0): 5 parts with
  injected title-block faults, no GD&T; too narrow. (4) Kaggle "Two
  Dimensional Engineering Drawings": page not readable without a browser.
  Only (1) is large and open enough. Its access request is the owner's
  (an outward-facing account action), and its unclear rights chain is the
  owner's call. If used, it would be `dev` only and screened like P1.0f
  (personal data excluded).
- 2026-12-05 decision (owner): MechAtlas is the phase-2 source; the owner
  requests access with their own account. Conditions: `dev` only, never
  training; the PDFs and images stay out of git (page hashes, DOI-like
  identifiers and the licence are committed, as in P1.0f); about 80
  drawings are screened first, and the work stops for the owner if any
  shows a company name, a confidentiality mark or personal data.
- 2026-12-05 decision (owner): the access request and the machine's
  Hugging Face login are planned for Monday 2026-12-07 (HQ backlog
  `dx-p1.2r-mechatlas-access`). Phase 2 waits; phase 1 and candidate (a)
  go ahead meanwhile.
- 2026-12-05 decision: the raw 9B joins phase 1 as a sixth setup. Its one
  `test` score (P1.1, 0.511 on the real sheets, the best of all setups)
  makes it the reference for "what a larger raw model reads"; about 10 GPU
  minutes, `dev` only. Within the brief's "phase 1 order and look".
- 2026-12-05 deviation: the first phase-1 pass scored only the teacher;
  the five local models ran out of GPU memory at load, because ollama
  kept the teacher loaded (19 GB) after its run. The script now unloads
  it (`keep_alive` 0) before each local model; the five are rerun with
  the same commands (no answer had been produced, so nothing is scored
  twice).
