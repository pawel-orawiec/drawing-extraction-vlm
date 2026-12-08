# Spec P1.2r — the real-drawing gap

**Status:** accepted 2026-12-05 (owner; plan "dx-real-gap", all four
questions answered with the recommended option); done 2026-12-08 (phase 2
dropped by the owner; candidate (a) scored once on `test`: no gain on real
sheets).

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

## Phase 2 — a second real `dev` set (MechAtlas)

**Source.** Hugging Face dataset `XUXU666/MechAtlas`, CC BY 4.0, gated
(the owner's account), pinned to revision `4df44919…` (2026-10-24).
49,662 drawing PDFs under `drawings/0000`–`0004`. Published after the
students' and the teacher's release ([ADR 0002](../adr/0002-model-family.md)),
though single drawings may be older. **`dev` only, never training.**

**Steps** (`drawing-mechatlas`, `src/drawing_extraction/mechatlas.py`):

1. **Sample** (done before access; the file list is public). All drawing
   paths at the pinned revision, sorted, shuffled with `random.Random`
   seeded by the SHA-256 of `"p1.2r-mechatlas-v1:sample"`; the first 200
   are kept. Committed: `benchmarks/human/p1.2r-mechatlas-v1/sample.json`.
2. **Fetch** (after access). The 200 PDFs (about 30 MB) go to
   `build/sources/p1.2r-mechatlas-v1/` (git ignored); each must start with
   `%PDF-`. Committed: `downloads.jsonl` (path, bytes, SHA-256). The PDFs
   are never committed.
3. **Screen** the first 80 in sample order, on the page-1 raster at the
   reference DPI, before any labelling and without model output. A sheet is
   excluded under P1.0f rules 1–4 (personal data; more than one part;
   unreadable value; nothing to score) or rule 5 (company name or
   confidentiality mark). Text-layer words that may be a company, a mark
   or a person are flagged for a closer look (`build/…-screen/facts.jsonl`,
   not committed: it may quote the drawing). **A rule-1 or rule-5 hit stops
   the work for the owner** (owner condition, 2026-12-05). Committed:
   `screening.jsonl`, one line per sheet: sheet id, `eligible` or
   `excluded`, rule and a reason that quotes nothing from the sheet.
4. **Set.** The first 60 eligible sheets in sample order form the set;
   later eligible ones are the reserve, used only to replace a sheet
   dropped during labelling (logged).
5. **Label** with the P1.0f method and rules: label A (Claude), label B
   (GPT through `codex exec`, read-only, never sees A), canonical
   comparison, text-layer check, owner adjudication of every disagreement.
   GPT output stays evaluation data (P1.0f, "Terms").
6. **Freeze** `benchmarks/frozen/p1.2r-mechatlas-v1.lock.json` (PNG and
   record hashes, PDF hashes, revision, licence), built like the human lock;
   `NOTICE.md` gives the attribution.

**Use.** The current student, candidate (a), the raw 4B and the teacher
are scored on it; the rule of phase 3 is applied to the 20 + 60 real `dev`
sheets together. If (a) still wins, phase 4 runs; if not, the report says
so and the current student stays.

## Phases 3–4

Phase 3: candidates (a) and (b), designed and chosen in the decision log
below. Phase 4: `scripts/p1_2r_test_cand_a.sh --go`, the frozen candidate's
`dev` command with `--split test --allow-test` on the combined root, once
(adapter hashes checked; a scored run is never repeated).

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

- [x] Phase 1: six setups scored on the 20 real `dev` sheets; diagnosis
      written; decision log names what it shows. (2026-12-06,
      `artifacts/p1.2r/dev-real/diagnosis.md`.)
- [ ] Phase 2: second real `dev` source, licence approved by the owner,
      screened, labelled, frozen. **Dropped by the owner 2026-12-08**
      (MechAtlas access not granted).
- [x] Phase 3: candidates (a) and (b) trained and scored on `dev`; one
      frozen (on the 20 real `dev` sheets only, phase 2 being dropped).
- [x] Phase 4: the frozen candidate scored once on `test` (2026-12-08,
      `artifacts/p1.2r/test/cand-a/`, `artifacts/test/summary.md`).
- [x] `ruff`, `mypy --strict`, `pytest` pass.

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
- 2026-12-06 result (phase 1, `artifacts/p1.2r/dev-real/diagnosis.md`;
  20 real `dev` sheets, wide intervals): critical F1 teacher 0.590,
  raw 4B 0.479, raw 9B 0.377, fine-tuned 4B 0.228, fine-tuned 2B 0.095,
  raw 2B 0.000 (no valid answer). Valid answers: teacher 15, raw 4B 18,
  raw 9B 14, fine-tuned 4B 12, fine-tuned 2B 11 of 20. Two causes stand
  out, both habits taught by the generated training sheets:
  1. **Trailing zeros dropped.** The students write `96` where the sheet
     prints `96.00`; the evaluator keeps trailing zeros significant (spec
     P1.0, decision 3). In the training data 86 % of dimension nominals
     are integers and none has a trailing zero; real CAD sheets print two
     decimals almost everywhere. Diagnostic on each setup's valid answers,
     dimension F1 by kind and nominal: fine-tuned 4B 0.294 as printed,
     0.799 with trailing zeros ignored; fine-tuned 2B 0.191 / 0.508; raw
     4B 0.910 / 0.918; teacher 0.958 / 0.958. Most of the students'
     dimension loss is this one habit, not misreading.
  2. **Thread class as a fit.** 5 of the 8–9 invalid answers of each
     student (and all 5 of the teacher's) put a thread class (`6H`) into
     `tolerance` as a fit, which the schema rejects, so the whole sheet
     scores as empty. The training sheets never print a thread class.
  Also seen: GD&T is weak for every setup (F1 0.07–0.33); the general-
  tolerance block is rarely copied exactly (0.05–0.21); the raw 9B is
  below the raw 4B here, unlike on `test` (20 sheets, overlapping
  intervals).
- 2026-12-06 decision (phase 3 design, from the phase-1 causes; brief
  autonomy "generator code within the approved candidates"): candidate (a)
  is a train-only template `iso_a3_t1` (group `train_only`, refused for
  `dev` and `test`): the `iso_a3_v1` sheet with content in the real
  sheets' conventions, labelled as printed:
  - each sheet prints its values with 0, 1, 2 or 3 decimals (2 most
    often), trailing zeros kept, tolerance values too;
  - thread callouts with a tolerance class in the designation
    (`M8x1.25 6H`, `M5x0.8 - 6H`), as the owner's rule of 2026-11-30;
  - fits on decimal nominals (`Ø6.60 H8`);
  - general tolerance as an ISO 2768 reference or an inch-style decimal
    table (`X. +/- 0.5 .X +/- 0.25 .XX +/- 0.125`), labelled verbatim in
    reading order;
  - redacted (black) title-block cells, labelled `null`.
  The lettering stays DejaVu Sans, so no held-out font reaches training.
  Training: 1 000 drawings as in run 1, half `iso_a3_v1` (run 1's first
  500 seeds) and half `iso_a3_t1`, same hyperparameters (250 steps).
  Candidate (b): run 1's data and settings with a quarter of the steps
  (`--max-steps 63`). Both on the 2B; selection rule as in the brief.
- 2026-12-06 result (candidate (a) code): template `iso_a3_t1` built
  (`src/drawing_extraction/synth/templates/iso_a3_t1.py`), refused for
  `dev` and `test`; its conventions are drawn from a separate random
  stream after sampling, so values never change, only how they print.
  `drawing-train-data --extra-template iso_a3_t1 --extra-drawings N` adds
  it to `train` (not `val`). 40 sheets pass the text-layer gate. Existing
  templates are unchanged: 12 sampled frozen sheets of `iso_a3_v1`,
  `iso_a3_h1` and `asme_b_h1` regenerate with their locked record and PDF
  hashes, so `GENERATOR_VERSION` stays 0.3.0. `pytest` 463 passed.
- 2026-12-06 decision (candidate (b) run detail): `--eval-every 21`
  instead of 50, so the 63-step run has three validation points to pick
  its adapter from (run 1 had five).
- 2026-12-06 result (candidate (b), `build/p1.2r/cand-b-2B`, 63 steps,
  best val loss 0.0047 at step 63, 32 min): critical F1 on the 20 real
  `dev` sheets 0.097 (current student 0.095), valid answers 10 of 20
  (11); on the 200 generated `dev` sheets 0.961 against 0.994 (schema
  validity 0.955 against 0.995). No gain on real sheets and 3.3 points
  lost on generated ones, so (b) fails the selection rule. Lighter
  training did not keep the raw model's reading of real sheets: the
  habits from phase 1 are learnt within the first steps.
- 2026-12-06 result (candidate (a), `build/p1.2r/cand-a-2B`, 250 steps,
  best val loss 0.00023 at step 200, 2.2 h): critical F1 on the 20 real
  `dev` sheets 0.305 [0.085, 0.480] against the current student's 0.095
  [0.000, 0.188]; valid answers 13 of 20 (11); on the 200 generated `dev`
  sheets 0.997 against 0.994, schema validity 1.000. Both phase-1 causes
  shrink: dimension F1 on valid answers 0.653 as printed and 0.657 with
  trailing zeros ignored (student 0.191 / 0.508), and one answer of 20
  puts a thread class into a fit (student 5). Still below the raw 4B
  (0.479) and the teacher (0.590) on these sheets. Diagnosis rerun with
  both candidates (`artifacts/p1.2r/dev-real/diagnosis.md`).
- 2026-12-06 decision (phase 3 choice): candidate (a) is the only
  candidate that meets the selection rule (best on real `dev`, generated
  `dev` not lower), so it is frozen as the phase-3 candidate: Qwen3.5-2B
  rev `15852e8c…` + `build/p1.2r/cand-a-2B/adapter`, merged, 2560 px,
  prompt `extract-v3`, the student's decoding. The intervals overlap
  (student's upper bound 0.188 above (a)'s lower bound 0.085), so on 20
  sheets this is a likely gain, not a proven one.
- 2026-12-06 decision (phase 4 timing): the `test` run waits for phase 2.
  The brief's phase 3 is "scored on … all real `dev` sheets", and its risk
  note says 20 sheets cannot tell a fix from noise. Phase 2 (MechAtlas,
  after the owner's access on 2026-12-07) re-checks (a) against the
  current student on more real `dev` sheets first; if (a) holds, it is
  scored once on `test`. Holding back costs nothing; a `test` run cannot
  be undone. The owner may say otherwise.
- 2026-12-06 decision (phase 2 preparation, before access): the sample of
  200 is drawn from the public file list (pool 49,662, the card's count)
  and committed; tooling `drawing-mechatlas sample|fetch|screen` with
  tests. Screening adds rule 5 (company name or confidentiality mark),
  the owner's MechAtlas condition. Phase 4 script prepared and dry-run
  only (adapter hashes match the `dev` run).
- 2026-12-08 decision (owner): phase 2 is dropped. MechAtlas access was
  requested on 2026-12-06 and is still not granted after two days, with no
  date in sight ("Can we omit this because we can't be sure if we get
  access to it?"). Phase 3's choice therefore rests on the 20 real `dev`
  sheets (a likely gain, not a proven one, as logged), and the phase-4
  `test` run, approved in the brief (question 4), goes ahead now. The
  MechAtlas sample and tooling stay committed; if access comes later the
  set may serve later work, never to re-choose this candidate after its
  `test` score.
- 2026-12-08 result (phase 4, `artifacts/p1.2r/test/cand-a/`, scored once,
  09:55–11:54 UTC, commit `8bd87f0`, clean, `rtx3090_server`; adapter
  hashes checked): critical F1 on the 540 `test` sheets 0.945 [0.930,
  0.959] against the frozen student's 0.892 [0.867, 0.916]; synthetic
  0.968 against 0.916; **human 0.230 [0.137, 0.341] against 0.282 [0.191,
  0.379]**; schema validity 0.943 (human 0.600, student 0.683); 5 human
  answers cut off (student 2). Per template: `asme_b_h1` 0.915 (student
  0.700), `iso_a3_h1` 0.960 (0.978), `iso_a3_v1` 0.997 (0.995).
  Reading (aggregates only; no `test` sheet, answer or error was opened):
  1. The gain seen on the 20 real `dev` sheets (0.095 → 0.305) does not
     hold on the 60 real `test` sheets: −5.1 pp, inside both intervals.
     Candidate (a) does not close the real-drawing gap.
  2. The large gain on the held-out inch template `asme_b_h1` (+21.5 pp)
     fits the diagnosed cause: that template prints inch values with
     trailing zeros (`0.010`, `1.00`), which `iso_a3_t1` teaches the model
     to keep. No `asme_b_h1` font or layout is in `iso_a3_t1` (DejaVu, the
     `iso_a3_v1` sheet); its content conventions overlap, so this is a
     gain on a convention, not proof of generalising to unseen layouts.
  3. The frozen student is unchanged; whether to adopt (a) is the owner's
     call (report `dx-real-gap`).
- 2026-12-08 decision (owner, after the report): (1) the frozen 2B student
  stays; candidate (a) is not adopted, and P1.3 and P2.2b are not re-run.
  Candidate (a) stays recorded here, in `artifacts/test/summary.md` and in
  `docs/journey.md` as a closed follow-up. (2) No further P1.2r round: no
  wait for MechAtlas, and the training-data rule stays synthetic only (no
  real drawings in training). P1.2r is closed. Practical takeaway, as the
  owner worded it: for a fixed, in-domain CAD template, use the fine-tuned
  2B student with W4A16 and the opt-in INT8 vision-attention plugin (high
  accuracy and throughput); for out-of-domain real drawings without
  in-domain training data, the raw 9B is the strongest local baseline
  (0.511 on the 60 real `test` sheets, above the 27B teacher's 0.484), and
  synthetic-only fine-tuning does not transfer to arbitrary human layouts.
