# Spec P1.0c — controlled degradation

**Status:** accepted 2026-11-19 for slice 3.
**Parent:** [`p1-0-eval-benchmark.md`](p1-0-eval-benchmark.md) ("Controlled
degradation"); extends [`p1-0-synthetic-generator.md`](p1-0-synthetic-generator.md).

## Problem

Real drawings arrive as scans and copies. The benchmark must measure how much
extraction quality drops when the same sheet is degraded, so the effect of
degradation is separated from the effect of content. The parent spec lists the
operations: scan-like noise, blur, rotation (± 2°), JPEG compression,
downscaling, uneven contrast, stamps and fold lines; level 0 (clean render)
exists for every sheet.

Choosing which levels each frozen split contains is the next slice (frozen
manifests); this slice provides the levels and the CLI to produce them.

## Representation

- A degraded variant is **its own sheet**: `sheet_id`
  `<template_id>-<seed:07d>-d<L>` for level `L ≥ 1`; level 0 keeps
  `<template_id>-<seed:07d>`. The evaluator, predictions and metric breakdowns
  (`degradation_level` in the manifest) need no change.
- A variant's record is the level-0 record, byte for byte: degradation never
  changes content. Its folder holds the same `sheet.pdf` (so the text-layer
  gate covers every manifest row), the degraded `sheet.png` at the reference
  size (200 DPI page size), and `meta.json` with `level0_sheet_id`,
  `degradation` (level and every sampled parameter) and the PNG hash.
- `degrade(png, template_id, seed, level)` is pure and deterministic: a
  `numpy` `PCG64` generator seeded from SHA-256 of
  `"{template_id}:{seed}:d{level}"`. Same pinned environment → same bytes.
  The JPEG codec version is recorded in `libraries`.

## Levels

Operations run in this order (paper first, then scanner): stamp, fold lines,
rotation, uneven illumination and ink fade, blur, down- and re-sampling,
noise and specks, JPEG round trip. The result is stored as 8-bit grayscale PNG.

| Operation | L1 light scan | L2 office scan | L3 poor copy |
|---|---|---|---|
| rotation (uniform, degrees) | ± 0.5 | ± 1.2 | ± 2.0 |
| effective resolution (DPI, area-averaged down, bicubic back up) | 200 | 150 | 110 |
| Gaussian blur σ (px at 200 DPI) | 0.5 | 0.8 | 1.1 |
| illumination gradient (paper darkening, random direction) | 5 % | 12 % | 20 % |
| ink contrast (1 = black ink stays black) | 1.00 | 0.90 | 0.80 |
| Gaussian noise σ (gray levels) | 3 | 6 | 10 |
| specks (dark pixels per million) | 0 | 10 | 40 |
| JPEG quality | 90 | 75 | 55 |
| stamp | no | probability 0.5 | yes |
| fold lines | 0 | 0 or 1 | 1 or 2 |

- **Stamp:** a rubber-stamp box with a text that carries no labelled meaning
  and no digits (`COPY`, `FOR REFERENCE ONLY`, `UNCONTROLLED`,
  `NOT FOR MANUFACTURE`), gray ink, rotated ± 15°, placed only where the
  level-0 image has **no ink** within a 2 mm margin. If no such place is found
  in 200 tries, no stamp is drawn and `stamp: null` is recorded.
- **Fold line:** a 1 px darker crease with a 3 mm soft shadow across the
  whole sheet, at about half the sheet width or height (± 15 mm). It may
  cross text; its darkening is at most 30 gray levels, so text stays readable.
- **Rotation guard:** every rotated level-0 ink pixel must stay on the page;
  otherwise generation fails (`GenerationError`). The smallest remaining paper
  margin is recorded (`rotation_margin_px`).

Smallest printed text on any template is 1.8 mm cap height (title-block cell
labels), i.e. ≈ 7.8 px at L3's 110 DPI; labelled values are larger.

## Interface

`drawing-generate ... --levels 0,1,2,3` (default `0`) writes one manifest row
per seed and requested level. Level 0 is always generated and gated by the
text-layer check, even when not written. `--levels` with any level above 0
and `--no-png` is refused.

`GENERATOR_VERSION` becomes `0.3.0`; level-0 outputs are unchanged.

## Known gaps

- No independent readability oracle: no OCR is pinned in this environment.
  Readability rests on the effective-resolution floor above, the no-overlap
  stamp rule and the human spot-check (30 sheets per benchmark version,
  including degraded ones).
- Degradation is synthetic and global per sheet; no perspective warp, no
  handwriting, no coffee stains, no partial occlusion of labelled text.
- Raster-only: degraded sheets have no degraded PDF (models read the PNG).

## Acceptance (slice 3)

- [x] `degrade` is byte-deterministic; level-0 golden hashes unchanged;
      degraded golden hashes pinned for two sheets.
- [x] Every degraded PNG has the level-0 size and grayscale mode; recorded
      parameters lie within the level's ranges.
- [x] Stamps never cover level-0 ink (checked independently from the image);
      stamps occur on L3 sheets; the rotation guard raises on a sheet with
      ink at the edge.
- [x] Mean difference from level 0 grows with the level over 5 seeds.
- [x] `--levels 0,3` writes two rows per seed with identical records; the
      text-layer check passes every row; the evaluator loads the root and the
      oracle scores 1.0; `--levels 2 --no-png` is refused.
- [x] Visual check of one sheet per level and template.
- [x] `ruff`, `mypy --strict`, `pytest` pass.

Batch evidence (30 seeds × 3 levels per template, 270 variants): no
generation errors; no stamp within 2 mm of level-0 ink; stamps on 30 / 30 L3
sheets and 11–17 / 30 L2 sheets. Smallest paper margin after rotation: 22 px
(`iso_a3_v1`), 6.6 px ≈ 0.8 mm (`iso_a3_h1`, its zone ticks reach 6 mm from
the edge), 42 px (`asme_b_h1`).

The level parameters are a first calibration from visual inspection; L3
remains clearly legible. Changing them is a spec change and a
`GENERATOR_VERSION` bump.
