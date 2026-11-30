# Spec P1.0e — human spot-check of the frozen synthetic benchmark

**Status:** accepted 2026-11-20 for slice 5 (tooling); the review itself is
done by the project owner.
**Parent:** [`p1-0-eval-benchmark.md`](p1-0-eval-benchmark.md) ("Label
validation" item 2, acceptance "Human spot-check of 30 sheets committed with
zero unresolved label errors"); benchmark
[`p1.0-synthetic-v1`](p1-0d-frozen-splits.md).

## Problem

The text-layer check proves that every labelled string is printed on the
sheet. It cannot prove that a value belongs to the right feature, that
nothing printed is missing from the labels, or that a degraded sheet is still
readable. A person checks this on a random sample. The sample is fixed in
code before anyone looks, so sheets cannot be picked to pass.

## Sample (30 sheets, one per drawing)

Drawn with `random.Random` seeded by SHA-256 of
`"p1.0-synthetic-v1:spot-check"`, without replacement, at most one sheet per
drawing:

| Split | Template | L0 | L1 | L2 | L3 | Sheets |
|---|---|---|---|---|---|---|
| `dev` | `iso_a3_v1` | 2 | 1 | 1 | 0 | 4 |
| `test` | `iso_a3_v1` | 2 | 1 | 1 | 2 | 6 |
| `test` | `iso_a3_h1` | 4 | 2 | 2 | 2 | 10 |
| `test` | `asme_b_h1` | 4 | 2 | 2 | 2 | 10 |
| | | 12 | 6 | 6 | 6 | 30 |

Every template, both splits and every level are covered; held-out templates
get two thirds of the sample because they are the newest code. Looking at
`test` labels is not tuning: nothing is changed to improve a score, and a
label error found here is fixed in the generator for a new benchmark version.

## Checklist (per sheet; answer yes / no / unsure)

1. **Values:** every listed label is printed on the sheet as listed (value,
   tolerance, fit, `N×` count). For `limits`, only max and min are printed;
   the listed nominal is the basic size (decision 6).
2. **Association:** each dimension has the right kind (linear, ⌀, R,
   chamfer, thread), and each GD&T frame, datum and surface symbol is listed
   with the right characteristic, zone, modifier and datum order.
3. **Completeness:** everything printed that the schema covers (dimensions,
   tolerances, fits, GD&T frames, datum symbols, surface-texture symbols,
   title-block fields, parts-list rows) appears in the labels. Nothing is
   missing.
4. **Title block and parts list:** listed fields match the sheet; fields
   listed as absent are blank on the sheet.
5. **Readability:** a person can read every listed value on this image
   (mainly degraded sheets).
6. **Artefacts:** no stamp, fold line, specks or noise hides or changes a
   listed value.

Every `no` or `unsure` needs a note. A sheet passes when all six are `yes`.

## Interface

- `drawing-spot-check prepare --lock L --output D` regenerates the 30 sheets
  into `D` (default `build/spot-check/`, git-ignored), checks every hash
  against the lock (fails on a mismatch), and writes `D/review.html`. The page
  works offline from `file://`: one sheet at a time, zoomable image, labels
  in readable form, the checklist, autosave in the browser, and a button that
  downloads `spot-check-results.json`.
- `drawing-spot-check verify --lock L --results R` checks that `R` covers
  exactly the sample, with every item answered and every `no`/`unsure` noted,
  and that each such item has a `resolution` (filled in after investigating:
  either "not a label error: …" or the fix and the new benchmark version).
  Exit 0 only if nothing is unresolved.
- Results are committed as
  `benchmarks/spot-check/p1.0-synthetic-v1.results.json`.

## Acceptance (slice 5, tooling)

- [x] The sample matches the table above, is the same on every run, and has
      one sheet per drawing (tested without generating).
- [x] `prepare` regenerates the sample with hashes matching the lock and
      writes a page that lists every sampled sheet; a tampered lock hash makes
      it fail.
- [x] `verify` rejects missing or extra sheets, unanswered items, `no`
      without a note, and unresolved `no`; accepts a complete all-`yes` file.
- [x] `ruff`, `mypy --strict`, `pytest` pass.

Evidence: `prepare` regenerates the 30 sheets in 7 s (12 processes, 70 MB)
with every hash matching the lock; the page renders in headless Chrome with
no script errors and shows all six questions and label tables.

## Acceptance (review, by the owner)

- [x] `benchmarks/spot-check/p1.0-synthetic-v1.results.json` committed;
      `verify` exits 0. (2026-11-30: 30 sheets, 180 answers, all `yes`,
      0 flagged; review model-assisted for sheets 1-20, see decision log.)

## Known gaps

- One reviewer, no second opinion; 30 sheets cannot show a rare error rate
  (zero errors in 30 bounds the per-sheet error rate below about 10 % at
  95 % confidence, not lower).
- The human-drafted slice is not sampled here; every one of its sheets is
  reviewed by the owner and ≥ 20 % are re-entered ([P1.0f](p1-0f-human-slice.md)).

## Decision log

- 2026-11-30 decision (owner): the review is model-assisted for sheets
  1-20 in page order and unassisted for sheets 21-30. Claude (Opus 5.5)
  compared every label of sheets 1-20 with the rendered image (not with
  the generator or its text layer), found no label errors, and wrote a
  per-sheet guide of what to look at; the owner then answers all 30
  sheets and remains the reviewer of record. Why: the owner is not a
  drafting specialist and asked for help; the unassisted last 10 keep a
  purely human sample. Known effect: the guide can anchor the owner's
  answers on sheets 1-20; disagreements are answered `no`/`unsure` with a
  note and investigated like any other flag.
- 2026-11-30 result: the owner's review of all 30 sheets (saved
  2026-11-30T10:35Z) has 180 answers, all `yes`, no notes;
  `drawing-spot-check verify` reports 30 passed, 0 flagged, 0 problems.
  Committed as `benchmarks/spot-check/p1.0-synthetic-v1.results.json`.
  Zero label errors in 30 sheets bounds the per-sheet error rate below
  about 10 % at 95 % confidence (Known gaps).
