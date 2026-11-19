# Spec P1.0a — synthetic sheet generator and text-layer check

**Status:** accepted 2026-11-19 for slice 1 (one ISO template, level-0 renders).
**Parent:** [`p1-0-eval-benchmark.md`](p1-0-eval-benchmark.md) ("Generator",
"Independent checks"); renderer per [ADR 0001](../adr/0001-sheet-renderer.md).

## Problem

Produce synthetic drawing sheets whose ground-truth record is correct by
construction, and an independent check that every labelled string is actually
printed on the sheet. This slice delivers one ISO template and the text-layer
check. Held-out templates and the ASME family are in
[P1.0b](p1-0b-heldout-templates.md), degradation in
[P1.0c](p1-0c-degradation.md); frozen split manifests are still to come.

## Inputs and outputs

`generate_sheet(template_id, seed) -> GeneratedSheet`, pure and deterministic:

| Output | Content |
|---|---|
| `record` | `drawing-extraction/v1` ground truth; passes `ground_truth_errors` |
| `pdf` | vector PDF, reportlab `invariant=1`, real text (no outlines) |
| `png` | 8-bit grayscale raster of page 1 at **200 DPI** by pypdfium2, Pillow PNG |
| `meta` | template, seed, generator version, attempt, scale, density, hard cases, absent fields, degradation, hashes, font hashes, library versions |

`drawing-generate` writes a benchmark root in the layout of
[`benchmarks/README.md`](../../benchmarks/README.md) plus
`sheets/<sheet_id>/{sheet.pdf,sheet.png,meta.json}`. `sheet_id` is
`<template_id>-<seed:07d>`; a degraded variant appends `-d<L>` (P1.0c).

### Determinism

`(GENERATOR_VERSION, template_id, seed)` → identical record, PDF bytes and PNG
bytes on the pinned environment (`uv.lock`, committed fonts). All labelled
values are produced as decimal strings from integers and `Decimal`; floats are
used only for drawing coordinates. Randomness comes from one
`random.Random` per attempt, seeded from SHA-256 of
`"{template_id}:{seed}:{attempt}"`. Any change that alters output bumps
`GENERATOR_VERSION`.

### Seeds and splits

| Split | Seed range |
|---|---|
| `dev` | 100 000 – 199 999 |
| `test` | 200 000 – 999 999 |
| `train` | ≥ 1 000 000 |

The CLI refuses a seed outside its split's range, so a training seed can never
produce a benchmark sheet. Freezing the actual `dev`/`test` manifests is a later
slice.

## Template `iso_a3_v1` (group: `seen`)

- A3 landscape 420 × 297 mm, ISO 5457 frame (left margin 20 mm, others 10 mm).
- Title block 180 mm wide at bottom right with drawing number, title,
  revision, material, scale, units, general tolerance, sheet, date and the
  first-angle projection symbol. Optional parts list directly above it.
- ISO 128 lines: thick 0.5 mm (visible outlines), thin 0.25 mm (dimension,
  extension, leader, hatch-free), dashed thin (hidden), chain thin (centre).
- ISO 3098-like lettering in DejaVu Sans, cap height 3.5 mm; stacked
  deviations at 0.7 × size. **Unidirectional** dimensioning (all text
  horizontal, ISO 129-1 method 2).
- Part family: rectangular plate, main view plus first-angle side view.
  Features drawn from the seed: outline with optional corner radii or
  chamfers, 4-hole pattern, central bore with optional chamfer, optional
  2 threaded holes, thickness. Hole-pattern dimensions under a position
  tolerance are drawn as theoretically exact (boxed) dimensions.
- Annotations: linear, diameter, radius, chamfer and thread dimensions;
  symmetric, deviation, limits and fit tolerances; GD&T flatness, parallelism,
  perpendicularity, position (with `Ⓜ`/`Ⓛ`); datum symbols A/B/C;
  ISO 21920/1302 surface-texture symbols (material removal required).
- Not produced by this template: `angular` dimensions and `in` units.
  Coverage of `angular` comes with a later template.

### Labelling conventions (P1.0 decisions 5 and 6)

These follow `benchmarks/examples/example-record.json` and the labelling guide:

- `count` on a dimension = the printed `Nx` prefix. Identical dimensions
  printed separately (e.g. width = height) are separate items, matched by
  multiplicity.
- `surface_finish.count` = number of surface-texture symbols on the sheet
  carrying the same parameter and value (the example's `Ra 0.8, count 2`).
- `limits`: `nominal` is the basic size, which is **not printed** (only
  `max` over `min`). The template only uses limits with `min ≤ nominal ≤ max`.
- `deviation` is never emitted with `upper == -lower`; such a zone is
  printed and labelled as `±`.
- An absent field leaves its title-block cell blank, and a sheet without GD&T
  has no datum symbols.

### Absent fields (rates per sheet, independent)

material 15 %, general tolerance 20 %, revision 20 %, GD&T (and datums)
25 %, surface finish 15 %, parts list 70 %.

### Difficulty record

`meta.density` = number of scored items (non-null title-block fields + list
items). `meta.hard_cases` ⊆ {`fit`, `stacked_deviation`, `limits`,
`gdt_modifier`, `three_datum_frame`, `multi_row_bom`, `count_prefix`,
`absent_fields`}. Manifest `tier`: `easy` (0–1 hard cases), `medium` (2–3),
`hard` (≥ 4).

### Layout failure behaviour

Every text, frame and symbol bounding box is recorded while drawing. A layout
is accepted only if no two boxes from different annotation groups overlap and
all boxes lie inside the frame. The renderer tries drawing scales 2:1, 1:1,
1:2, 1:5 in order; if none fits, the attempt is discarded and the next attempt
re-samples the part (at most 20 attempts, then a hard error). Text and symbols
must not touch another annotation's extension, dimension or leader lines;
lines may cross lines. On seeds 100 000 – 100 099, 72 sheets lay out on the
first attempt and none needs more than 5.

## Text-layer check (independent oracle)

`drawing_extraction.textlayer` does not import the generator. It derives the
**expected printed strings** from the record alone, using drafting conventions
(ISO 129 prefixes, ISO 1101 symbols), and searches the PDF text extracted by
**pypdfium2** (a different library from reportlab).

- Primary extraction: each PDF text object separately, joined by newlines —
  independent of the extractor's reading order and spacing heuristics. A text
  object that continues the previous one on the same baseline (a font switch
  inside one string) is joined to it ([P1.0b](p1-0b-heldout-templates.md)).
- Cross-check: pdfium page text and, when installed, `pdftotext -layout`.
  Composite needles may span lines there, so cross-check results are reported,
  and the primary check is the gate.
- Matching: whitespace-flexible regular expressions with number boundaries (a
  number is not preceded or followed by a digit or decimal separator) and word
  boundaries for text. `⌀` and `Ø` are both accepted, as are `x` and `×`.
- **Multiplicity:** each needle must occur at least as many times as the
  record requires it (e.g. `Ra 0.8` with `count 2` → two occurrences;
  datum `A` once per symbol and once per frame reference).

| Record content | Needle |
|---|---|
| title-block field | literal value |
| linear / diameter / radius | `[Nx] value`, `[Nx] ⌀value`, `[Nx] Rvalue` |
| chamfer | `[Nx] value x angle°` |
| thread | `[Nx] designation`; designation must start with `M{nominal}` |
| symmetric / fit | with the dimension: `[Nx] [⌀]value ±v`, `[Nx] [⌀]value H7` |
| deviation | signed `upper`, `lower` (`+` optional; zero may carry either sign) |
| limits | `[Nx] [⌀]max`, `min`; nominal not printed, must lie in `[min, max]` |
| GD&T frame | ISO 1101 symbol, `[⌀]tolerance`, `Ⓜ`/`Ⓛ`, each datum letter |
| datum | letter |
| surface finish | `Ra value` / `Rz value` × count |
| BOM row | item, part number, description, material, quantity |

Reverse checks (absent fields must not be printed): no ISO 1101 symbol when
`gdt` is empty; no `Ra`/`Rz` requirement when `surface_finish` is empty; no
`ISO 2768` when `general_tolerance` is null.

What the check cannot see: a printed value that is wrong *and* also labelled
wrong in the same way (the generator would have to print the label it
stores — which is exactly what is checked), the geometric association of a
value with its feature, and the unprinted `limits` nominal. The human
spot-check covers association.

## Acceptance (slice 1)

- [x] For seeds 100 000 – 100 099: every record passes `ground_truth_errors`,
      the primary text-layer check passes, and the reverse checks pass; the
      seeds cover every tolerance type, every produced dimension kind and every
      hard case (`tests/test_generator.py`).
- [x] Regenerating 5 seeds gives identical record, PDF and PNG hashes; 3 seeds
      are pinned in `tests/data/generator_golden.json`.
- [x] Every glyph drawn is present in its assigned committed font (enforced at
      draw time; `MissingGlyphError`).
- [x] Mutation tests: changing a labelled tolerance, nominal, count, fit case
      (`H7`→`h7`), limits, datum, modifier, GD&T value, surface-finish count,
      BOM quantity or title field makes the check fail; labelling a sheet that
      shows GD&T as GD&T-free makes the reverse check fail.
- [x] The generated root loads with `load_benchmark`; the oracle predictor
      scores critical F1 1.0 and FPR 0, the empty predictor recall 0 and FPR 0.
- [x] `ruff`, `mypy --strict`, `pytest` pass.

## Known gaps (next slices)

- Reverse checks cover GD&T, surface texture and general tolerance only; a
  printed material or revision labelled `null` is not detected yet.
- Bare numbers in the parts list or title block can satisfy a weak needle
  such as a linear `8` (counted by multiplicity, but not by location).
- The pdfium page-text and `pdftotext` cross-checks fail on roughly one sheet
  in eight because reading-order extraction merges a stacked deviation into
  its nominal (`20` + `0` → `200`); they are informational only.
- Leaders crossing other leaders or geometry are allowed; text overlapping
  any line or text is not.
