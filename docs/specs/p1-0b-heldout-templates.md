# Spec P1.0b — held-out templates (ISO and ASME/inch)

**Status:** accepted 2026-11-19 for slice 2.
**Parent:** [`p1-0-eval-benchmark.md`](p1-0-eval-benchmark.md) ("Benchmark
composition", decision 1); extends [`p1-0-synthetic-generator.md`](p1-0-synthetic-generator.md).

## Problem

At least 25 % of synthetic `test` sheets must use layouts, title blocks and
font/line styles that never appear in `train` or `dev`, and the ASME Y14.5 /
inch family must appear only there. Otherwise a model that memorized the one
seen layout would score as if it could read drawings.

This slice adds two held-out templates and the guard that keeps them out of
`train` and `dev`. Degradation and frozen manifests are still later slices.

## What changes for every template

- Templates share one plate renderer (`synth/templates/plate_sheet.py`).
  A template supplies a `Layout`: page and frame, drawing scales, a `Style`
  (fonts, line widths, cap height), printed number forms, title block, parts
  list and projection symbol. The sampler takes the template's `Vocabulary`
  (units, value lists, clearances).
- `iso_a3_v1` output stays **byte-identical**: its golden record/PDF/PNG
  hashes do not change. `GENERATOR_VERSION` becomes `0.2.0` because new
  templates exist.
- **Split guard:** `drawing-generate` refuses a `held_out` template for `dev`
  or `train` (`GenerationError`), the same way it refuses an out-of-range seed.

## Template `iso_a3_h1` (group `held_out`)

| Aspect | Seen `iso_a3_v1` | Held-out `iso_a3_h1` |
|---|---|---|
| Lettering | DejaVu Sans, upright | Noto Sans Italic (ISO 3098 type B, sloped) |
| Line group (ISO 128) | 0.5 / 0.25 mm | 0.7 / 0.35 mm |
| Decimal sign | point | **comma** (`0,02`, `+0,021`) |
| Title block | 3 rows, labels upper case | ISO 7200-like: "Title", "Identification number", "Rev.", "Date of issue", "Sheet", … in sentence case; material and tolerances in a row above |
| Parts list | header at bottom, Item / Part number / Description / Qty / Material | header at bottom, **Pos. / Qty / Description / Part no. / Material** |
| Frame | ISO 5457 border, centring marks | same border, centring marks plus zone ticks (no zone letters, so no stray letters reach the text layer) |

Content and units (mm, ISO 286 fits, ISO 2768) come from the same vocabulary
as `iso_a3_v1`; the projection is first angle.

## Template `asme_b_h1` (group `held_out`, inch)

- ANSI B sheet, 17 × 11 in, 0.5 in border; Liberation Sans, 0.12 in
  (3.05 mm) lettering; lines 0.6 / 0.3 mm; **third-angle** projection symbol.
- **Inch decimal style (ASME Y14.5):** no leading zero (`.250`); every
  dimension and tolerance has three decimals; a zero deviation is printed
  with its sign and the same decimals (`+.005` over `-.000`).
- Count prefix `4X`, chamfer `.030 X 45°`, radius `4X R.125`, diameter `⌀`.
- Tolerances: `±`, unilateral/unequal deviations, limits. **No fits** (ISO
  286 is metric) and **no threads** in this slice (see gaps).
- GD&T per ASME Y14.5 (same symbols, frames and datum feature symbols as ISO).
- Surface texture: symbol with `Ra` and a microinch value (`Ra 63`).
- Title block (ASME Y14.1-like): TITLE, DWG NO., REV, SCALE, SHEET, DATE,
  MATERIAL, a general-tolerance block and "UNLESS OTHERWISE SPECIFIED:
  DIMENSIONS ARE IN INCHES". Titles and parts-list descriptions upper case.

### Labelling conventions for inch sheets (P1.0 decision 7)

Labels stay "what is printed", in canonical form:

| Printed | Label |
|---|---|
| `.250` | `"0.250"` (canonical decimal; trailing zeros kept) |
| `-.000` deviation | `"0.000"` (negative zero is zero) |
| `DIMENSIONS ARE IN INCHES` | `units: "in"` (the enum value) |
| general-tolerance block `X.XX ±.01  X.XXX ±.005` | `general_tolerance: "X.XX ±.01 X.XXX ±.005"` (verbatim, whitespace collapsed) |
| `SHEET 1 OF 1` cell value `1 OF 1` | `sheet: "1 OF 1"` (as printed) |
| `Ra 63` | `{parameter: "Ra", value: "63"}` (microinches; the schema does not convert) |

## Text-layer check changes

Still derived from the record alone (no generator import):

- A decimal whose integer part is 0 may be printed without it (`.250`).
- A count prefix and the chamfer sign may be `x`, `X` or `×`.
- A zero deviation may carry either sign (`-.000`).
- `units` needle: `mm` → `mm`; `in` → `in`, `INCH` or `INCHES` as a word.
- **Stronger needles:** a symmetric tolerance or a fit is matched together
  with its dimension (`[Nx] ⌀20 h6`, `35 ±0.1`), so a `±.005` in the
  general-tolerance block cannot satisfy a dimension's tolerance.
- New reverse check: no `X.XX`/`X.XXX` general-tolerance block when
  `general_tolerance` is null.
- **Continuation joining:** a font switch inside one printed string (the
  held-out fonts take `⌀` from Noto Symbols, so `4X ⌀.257` is three PDF text
  objects) would hide a count prefix from the "no prefix" rule. The primary
  extraction joins a text object to the previous one when both are upright,
  share the baseline and the gap is at most 0.4 em; separate strings on these
  sheets (cells, columns) are at least 0.5 em apart. Found by the mutation
  tests, which failed on held-out sheets before this rule.
- **Limits consistency:** the unprinted basic size of a limit dimension must
  lie within its printed limits (`min ≤ nominal ≤ max`), so a wrong nominal is
  caught although it is not on the sheet.
- Drawing numbers in the inch vocabulary use multi-letter prefixes (`DWG-`,
  `SK-`, `MFG-`): a lone `D` would satisfy a datum `D` needle.

## Known gaps

- No inch threads (`1/4-20 UNC-2B`): the nominal would be an unprinted
  fraction-to-decimal conversion; needs its own labelling decision.
- Traditional ASME surface texture (microinch value without `Ra`) is not
  produced.
- Held-out sheets draw GD&T and `⌀` glyphs with the Noto symbol fonts, which
  seen sheets also use for a few symbols; the lettering font, line group,
  layouts and number style are fully disjoint.
- Material and revision printed but labelled null are still not caught by a
  reverse check.

## Acceptance (slice 2)

- [x] `iso_a3_v1` output unchanged after the refactor: record and PDF hashes
      identical for all of seeds 100 000 – 100 099, record/PDF/PNG for the 3
      golden seeds.
- [x] For seeds 200 000 – 200 099 of each held-out template: records are
      valid, the primary text-layer check and the reverse checks pass, and
      the template's tolerance types, dimension kinds and hard cases occur
      (inch: all but fits and threads). Layout: `iso_a3_h1` 74 / 100 on the
      first attempt (max 4), `asme_b_h1` 88 / 100 (max 3).
- [x] One golden seed per held-out template; 2-seed regeneration per held-out
      template is byte-identical.
- [x] Mutation tests pass on all three templates (fit mutation skipped on
      inch sheets, which print no fits); hand-written inch text cases (`.250`
      vs `0.250`, `-.000`, `4X`, the units note, `±` away from its dimension)
      pass and fail as expected; continuation joining tested on a hand-made PDF.
- [x] `drawing-generate --template iso_a3_h1 --split dev` (and `train`) is
      refused.
- [x] Oracle / empty predictors give the expected extremes on a generated
      `asme_b_h1` test root.
- [x] `ruff`, `mypy --strict`, `pytest` pass.

Cross-checks (informational) on 100 sheets each: `iso_a3_h1` page text 87,
`pdftotext` 86 (stacked deviations, as on the seen template); `asme_b_h1` 100
and 100.
