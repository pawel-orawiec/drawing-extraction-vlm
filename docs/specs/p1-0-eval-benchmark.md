# Spec P1.0 — deterministic evaluation benchmark

**Status:** accepted 2026-11-19. Teacher choice deferred to `P1.1`. Gate
`P1.0` accepted by the owner 2026-12-04 (decision 9).
Amended 2026-11-30: the human-drafted slice comes from an openly licensed
set of real drawings ([P1.0f](p1-0f-human-slice.md)), not owner drafting.

## Problem

Every later gate (`P1.1`–`P1.3`) compares models, adapters and engines by
extraction quality. Without a frozen benchmark with trustworthy labels and a
deterministic evaluator, none of those comparisons mean anything. `P1.0`
delivers the benchmark, the output schema and the evaluator — not a model.

## Why synthetic-first

No openly licensed benchmark for structured extraction from mechanical
drawings was found (November 2026). Published work (e.g. arXiv 2411.03707,
2506.17374, 2510.21862) uses in-house or web-scraped sets of 400–1,400 drawings
without a clear redistribution license. Labelling real drawings by hand is also
the most expensive and error-prone step for a 10–15 h/week budget.

Therefore:

- **Synthetic sheets are the backbone.** A generator draws each sheet from a
  structured record, so the record *is* the ground truth by construction.
- **A small human-drafted slice** checks that results transfer beyond the
  generator's own visual style.
- **No scraped drawings** enter the committed or published benchmark. Public
  drawings enter only under a licence that permits redistribution and
  machine-learning use, pinned by DOI and file hash
  ([P1.0f](p1-0f-human-slice.md)).

## Output schema (`drawing-extraction/v1`)

One JSON object per sheet. Every field is always present; absent information is
`null` (scalars) or `[]` (lists). Units are those printed on the drawing; the
schema states them, it does not convert.

```text
title_block:
  drawing_number, title, revision, material, scale, units ("mm" | "in"),
  general_tolerance (e.g. "ISO 2768-m"), sheet (e.g. "1/2"), date (ISO 8601)
dimensions[]:
  kind ("linear" | "diameter" | "radius" | "angular" | "chamfer" | "thread"),
  nominal (decimal string), count (int, "4x" -> 4, default 1),
  tolerance: null | { type: "symmetric", value }
                   | { type: "deviation", upper, lower }
                   | { type: "limits", max, min }
                   | { type: "fit", designation (e.g. "H7", "g6", "H7/g6") },
  thread_designation (e.g. "M8x1.25") | null   — set exactly when kind = "thread",
  angle (decimal string, degrees) | null       — set exactly when kind = "chamfer" ("1x45°")
gdt[]:
  characteristic (ISO 1101 name, e.g. "position", "flatness"),
  tolerance (decimal string), diameter_zone (bool),
  material_condition ("M" | "L" | null), datums (ordered list, e.g. ["A","B"])
datums[]:            letters of datum feature symbols shown
surface_finish[]:    { parameter ("Ra" | "Rz"), value (decimal string), count }
bom[]:               { item, part_number, description, quantity, material }
```

Numbers are decimal **strings** (`"0.02"`, `"-0.013"`) so that the evaluator
compares exactly what was printed, never a float rounding.

The JSON Schema file lives in `src/` and is the single source for validation,
constrained decoding (later `XGrammar`/`Outlines`) and documentation.

## Benchmark composition (v1)

| Split | Synthetic | Human-drafted | Use |
|---|---|---|---|
| `train` | unbounded, generator seeds `≥ 1 000 000` | — | training only (P1.2) |
| `dev` | 200 | ≥ 20 | prompt/hyper-parameter tuning, debugging |
| `test` | ≥ 450 | ≥ 50 | reporting only; never used for tuning |

- `test` total ≥ 500 sheets (gate requirement).
- Synthetic `dev` and `test` are frozen as `p1.0-synthetic-v1`
  ([P1.0d](p1-0d-frozen-splits.md)): 200 / 480 sheets, each drawing clean and
  at one degraded level, test 50 % held out.
- **Held-out templates:** at least 25% of synthetic `test` sheets use sheet
  layouts, title-block designs and font/line styles that never appear in
  `train` or `dev`. Results are reported separately for seen and held-out
  templates, so memorized layout cannot pass as extraction skill.
- **Difficulty tiers**, recorded per sheet: annotation density (count of
  scored items), degradation level, and presence of hard cases — fits,
  stacked deviations, GD&T with datums and modifiers, multi-row BOMs,
  `count`-prefixed dimensions, deliberately absent fields.
- **Absent fields are designed in:** a controlled share of sheets omit
  material, general tolerance, BOM, GD&T or revision, so the false-positive
  rate is measured, not assumed.

### Controlled degradation

Applied after rendering, parameters recorded per sheet: scan-like noise, blur,
rotation (± 2°), JPEG compression, downscaling, uneven contrast, stamps and
fold lines. Level 0 (clean vector render) exists for every sheet, so the
effect of degradation can be separated from the effect of content. Levels 1–3,
their parameters and the variant sheet ids: [`p1-0c-degradation.md`](p1-0c-degradation.md).

## Generator

Implementation contract: [`p1-0-synthetic-generator.md`](p1-0-synthetic-generator.md).

- Python, deterministic: `(generator version, template id, seed)` → identical
  record, identical vector file and identical PNG bytes on the same pinned
  environment.
- Draws real drafting entities (views with outlines and hidden lines, dimension
  lines and arrows, tolerance text, fit designations, GD&T feature control
  frames, datum symbols, surface-finish symbols, title block, BOM table).
- Output per sheet: `record.json` (ground truth), vector `PDF`, raster `PNG` at
  a fixed reference DPI, and `meta.json` (template, seed, degradation, tier,
  generator commit, fonts, renderer versions).
- Fonts are pinned and redistributable (OFL or equivalent), committed with
  their license.
- Renderer: `reportlab` vector PDF with our own drafting primitives,
  rasterized by `pypdfium2`; fonts committed (DejaVu Sans, Noto Sans Symbols /
  Symbols2 / Math). Decided by
  [ADR 0001](../adr/0001-sheet-renderer.md) after a spike showed that `ezdxf`
  renders all text as outlines, which would make the text-layer check
  impossible.

## Human-drafted slice

Contract: [`p1-0f-human-slice.md`](p1-0f-human-slice.md) (amended
2026-11-30; originally owner-drafted FreeCAD sheets).

- Real human-drafted drawings from an openly licensed record (CC BY 4.0,
  published after the scored models' release dates), screened, split by a
  fixed seed and pinned by DOI and file hash. No drawings from employers or
  clients, and no web drawings without such a licence.
- Labelled in the same schema by two independent models (Claude and a GPT
  model); the owner adjudicates every disagreement and checks a seeded
  sample of sheets in full; the automated text-layer check below confirms
  every labelled value on sheets with a text layer.

## Evaluator

Input: a benchmark root (`benchmark.json`, `manifest.jsonl`,
`records/<sheet_id>.json`; layout in `benchmarks/README.md`) and a directory of
predicted `<sheet_id>.json`. Output: a versioned metrics JSON in `artifacts/`
plus a per-sheet JSONL table.

- The evaluator refuses to run if any ground-truth record is schema-invalid or
  not canonical.
- A prediction that is missing, not JSON or schema-invalid counts as invalid
  and is **scored as an empty record**: it loses recall but never adds false
  positives. Schema validity is reported as its own metric.
- Undefined ratios (0/0, e.g. precision of an empty prediction) are reported as
  `null`, never as 0 or 1.
- Prediction schema accepts printed decimal spellings (`0,02`, `.02`, `+0.02`,
  U+2212 minus); ground truth must already be canonical.

### Normalization (exact, documented, unit-tested)

- Whitespace collapsed; decimal comma → point; leading `+` removed; `.02` →
  `0.02`; trailing zeros are significant (`0.020` ≠ `0.02`, decision 3).
- Fit designations case-sensitive (`H7` ≠ `h7` — they are different fits).
- `±0.02` ≡ `{symmetric, "0.02"}`; a deviation `+x / -x` is the same
  tolerance zone and is canonicalized to `symmetric`.
- Typographic minus (U+2212) and dashes → `-`; `-0` → `0`; redundant leading
  zeros removed. Text: Unicode NFC and whitespace collapse only; `×` → `x` in
  thread designations.
- Comparison (evaluator 1.2.0, decision 8): whitespace never counts when two
  texts are compared (`M8 x 1.25` = `M8x1.25`, `Cast Iron, White` =
  `Cast Iron,White`). In thread designations `x`, `X` and `×` are one sign,
  and a dash before the tolerance class is optional (`M12x1.75-6H` =
  `M12 x 1.75 6H`). Case and every other character still count (`H7` ≠ `h7`,
  `6H` ≠ `6g`, `ISO 2768-mK (UOS)` ≠ `ISO 2768-mK`). Stored records keep their
  canonical spelling.
- No fuzzy matching, no edit-distance credit.

### Metrics

1. **Schema validity rate** — share of sheets whose prediction parses and
   validates against `drawing-extraction/v1`.
2. **Scalar exact match** — per `title_block` field, over sheets where the
   field is present in ground truth.
3. **List-field precision / recall / F1** — per list (`dimensions`, `gdt`,
   `datums`, `surface_finish`, `bom`), by **multiset matching of whole
   canonical items**. An item counts only if every sub-field matches
   (e.g. nominal, kind, count *and* tolerance). Duplicates count by
   multiplicity.
4. **Tolerance/fit exact match** — the `P1.0` headline field: recall and
   precision over dimensions that carry a tolerance or fit, matched as whole
   items.
5. **Absent-field false-positive rate** — over all (sheet, field) pairs where
   ground truth is `null`/`[]`, the share where the prediction is non-empty.
6. **Critical-field F1** — micro-F1 over `dimensions` with tolerance,
   `gdt`, and `title_block.material`; this is the number `P1.2` improves by
   +20 pp.

All metrics are reported overall and by split, template group (seen /
held-out), source (synthetic / human), degradation level and difficulty tier,
with sheet counts. Confidence intervals by bootstrap over sheets (fixed seed);
sheets sharing a manifest `cluster` (a clean sheet and its degraded twin) are
resampled together, and `cluster` is not a breakdown
([P1.0d](p1-0d-frozen-splits.md), evaluator 1.1.0).

## Independent checks (the oracle problem)

The evaluator and the generator share the schema, so passing tests on generated
data alone does not prove the labels are right. Independent evidence:

1. **Text-layer check.** For every synthetic sheet, every printed string in the
   ground truth (nominal values, tolerances, fits, title-block fields, BOM
   cells) must occur in the vector PDF's text layer, extracted with a separate
   library (`pdftotext` / PyMuPDF). A label that is not on the drawing fails
   the build.
2. **Human spot-check.** 30 random sheets per benchmark version reviewed
   against a written checklist; results committed.
3. **Evaluator self-tests.** Hand-written predictions with known scores:
   perfect → all 1.0; empty → recall 0 and FPR 0; one hallucinated field →
   exactly predicted FPR; swapped `H7`/`h7` → miss; `0,02` vs `0.02` → match.
4. **Determinism test.** Regenerating a sample of sheets reproduces identical
   record and image hashes.

## Storage and versioning

- Git holds: generator code, templates, fonts, seeds and split manifests, the
  human-drafted source lock (DOI, file hash, licence) and labels, and the
  evaluator. The human-drafted source PDF is fetched and hash-checked, not
  committed.
- Rendered sheets are not committed (≈ 150 MB+). Each benchmark version is
  regenerated from its manifest and, for release, published as a versioned
  dataset (Hugging Face) with manifest hashes.
- `benchmark_version` is bumped on any change that alters records or images;
  metrics from different versions are never compared.

## Acceptance (gate P1.0)

- [x] `test` ≥ 500 sheets: ≥ 450 synthetic (≥ 25% held-out templates) and
      ≥ 50 human-drafted; `dev` as specified. (2026-12-04, combined roots:
      `test` 540 = 240 seen + 240 held-out synthetic + 60 human; `dev` 220 =
      200 synthetic + 20 human.)
- [x] Every ground-truth record validates against `drawing-extraction/v1`.
      (2026-12-04: `load_benchmark` refuses any invalid or non-canonical
      record and loads both combined roots.)
- [x] Text-layer check passes for 100% of synthetic sheets. (2026-12-04,
      `artifacts/p1.0/acceptance/textlayer-*.json`: 0 of 680 synthetic
      sheets fail; the human sheets' misses are resolved in P1.0f.)
- [x] Human spot-check of 30 sheets committed with zero unresolved label errors.
      (2026-11-30, `benchmarks/spot-check/`; model-assisted for 20 of 30,
      see `p1-0e-spot-check.md`.)
- [x] Evaluator self-tests and determinism test pass in CI-equivalent local run.
      (2026-12-04, commit b65eaaa: 412 passed, 9 skipped.)
- [x] A trivial reference predictor (empty output) and an oracle predictor
      (ground truth) produce the expected metric extremes on the full `test`
      split. (2026-12-04, `artifacts/p1.0/acceptance/test-{empty,oracle}.json`,
      540 sheets: empty gives every recall and F1 0, FPR 0; oracle gives 1.0
      everywhere, for both sources.)
- [x] Python toolchain defined (`uv`, `ruff`, `mypy`, `pytest`) and recorded in
      `AGENTS.md`.

## Out of scope for P1.0

Running any VLM, choosing the student or teacher model, resolution sweeps
(`P1.1`), training data volume (`P1.2`), assembly drawings with multiple parts
per sheet beyond a BOM table, and handwritten drawings.

## Decisions

1. **Drafting standards (v1):** ISO (metric; ISO 286 fits, ISO 1101 GD&T,
   ISO 2768 general tolerances) in all splits, plus an ASME Y14.5 / inch
   template family used **only** in the held-out `test` group.
2. **Human-drafted slice:** ≥ 50 `test` + ≥ 20 `dev` sheets drafted by the
   project owner (estimated 10–15 hours of drafting and labelling).
   Amended 2026-11-30 (owner): the sheets come from the openly licensed
   Zenodo record 10.5281/zenodo.24167336 instead (20 `dev` + 60 `test`,
   [P1.0f](p1-0f-human-slice.md)); counts and checks unchanged.
3. **Trailing zeros are significant:** `0.020` ≠ `0.02`. The evaluator scores
   what is printed.
4. **Teacher model:** deferred to the `P1.1` spec. Ground truth comes from the
   generator, not a teacher, so the teacher is needed mainly as a quality
   reference and possibly for training-data variants. Its terms must allow
   the intended use before any of its outputs enter training data
   (`AGENTS.md` data rules); an open-weights teacher avoids that question.
5. **Repeated surface-texture requirements** (decided 2026-11-19): one
   `surface_finish` item per (parameter, value); `count` is the number of
   symbols on the sheet showing it. Repeated dimensions printed separately
   stay separate items.
6. **Limit dimensions** (decided 2026-11-19): `nominal` is the basic size
   even though only the limits are printed (`⌀6.012/6.000` → `nominal: "6"`).
7. **Inch sheets** (2026-11-19, spec P1.0b): values are canonical decimals
   (`.250` → `"0.250"`, `-.000` → `"0.000"`); `units: "in"` comes from the
   "DIMENSIONS ARE IN INCHES" note; an inch general-tolerance block is
   labelled verbatim with whitespace collapsed (`"X.XX ±.01 X.XXX ±.005"`);
   `sheet` is labelled as printed (`"1 OF 1"`); `Ra 63` is a microinch value,
   not converted.
8. **Spacing is not a reading error** (owner, 2026-12-04; evaluator
   1.1.0 → 1.2.0). The `test` label review showed two careful readers
   writing the same printed thread as `M38x1.5` and `M38 x 1.5`, `M12X1.25`
   and `M12x1.25`, `M12 x 1.75 - 6H` and `M12x1.75 6H`. Scoring such pairs as
   different would measure spelling, not reading. Text comparisons ignore
   whitespace everywhere; threads also ignore `x`/`X`/`×` and an optional
   dash before the tolerance class (see Normalization). Decided before any
   model was scored on `test`. Re-scoring all 48 `dev`/`select` metrics
   files stored under 1.1.0 with 1.2.0 from their saved predictions changes
   no point metric. The stored files are left as recorded under 1.1.0.
9. **Gate P1.0 accepted** (owner, 2026-12-04, after the P1.0f report). The
   benchmark is `p1.0-synthetic-v1` + `p1.0-human-v1`, built as one root per
   split with `drawing-build-benchmark --lock <synthetic> --lock <human>`
   (`dev` 220 sheets, `test` 540). The acceptance boxes above that are still
   open are checked with their evidence before the first model is scored
   on `test`; a box that fails stops the `test` runs.
