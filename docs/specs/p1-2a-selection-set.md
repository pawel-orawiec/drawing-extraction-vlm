# Spec P1.2a — selection set with an unseen layout

**Status:** accepted 2026-11-25 (owner chose a third layout used only for
selection, so the `test` held-out layouts stay unseen; details below written
by the agent and reviewable).
**Parent:** [`p1-2-finetune.md`](p1-2-finetune.md) ("Training data", the
2026-11-25 question in its decision log). Extends
[`p1-0b-heldout-templates.md`](p1-0b-heldout-templates.md) and
[`p1-0d-frozen-splits.md`](p1-0d-frozen-splits.md); changes neither.

## Problem

`dev` holds only the seen template `iso_a3_v1`, the one the students are
trained on. Fine-tuned runs score 0.9995 and 1.000 on it, so `dev` can no
longer choose between runs (vision LoRA, data size, smaller students) and
says nothing about layouts the model has not seen. The `test` held-out
templates must not be used for selection: choices tuned against them would
make the final "unseen layout" score optimistic.

## Solution

A third template, `iso_a3_s1`, in a new template group **`selection`**, and a
small frozen benchmark built from it.

- **Guard:** a `selection` template produces `dev` sheets only. `train` and
  `test` refuse it (`GenerationError`), as `held_out` templates are refused
  outside `test`. Its lettering font appears on no other template.
- **What it is for:** choosing between finished runs and between student
  sizes, and an early, indicative measure of generalisation to a new layout.
  It is not a gate metric and does not replace `test`.
- **Set:** `p1.2-select-v1`, `dev` split, `iso_a3_s1` seeds 150 000 – 150 099
  (inside the `dev` range, disjoint from frozen `dev` 100 000 – 100 099):
  100 drawings, 200 sheets, level 0 plus level `1 + i mod 3` as in
  `p1.0-synthetic-v1`. Lock `benchmarks/frozen/p1.2-select-v1.lock.json`,
  written by `drawing-freeze --set p1.2-select-v1`, rebuilt with
  `drawing-build-benchmark` (the set is read from the lock).
- **Scoring:** the existing evaluator and harness, unchanged; the students at
  2560 px as on `dev`.

## Template `iso_a3_s1` (group `selection`)

| Aspect | `iso_a3_v1` (seen) | `iso_a3_h1` / `asme_b_h1` (test only) | `iso_a3_s1` (selection) |
|---|---|---|---|
| Lettering | DejaVu Sans | Noto Sans Italic / Liberation Sans | **Liberation Mono** (monospaced, CAD-plotter look) |
| Lines (thick / thin) | 0.5 / 0.25 mm | 0.7 / 0.35 / 0.6 / 0.3 mm | **0.35 / 0.18 mm** |
| Frame | ISO border 20 / 10 mm, centring marks | + zone ticks / ANSI B | **25 / 12 mm margins, no centring marks** |
| Title block | 3 wide rows, labels above values | ISO 7200-like / ASME Y14.1-like | **narrow two-column list** (label left, value right), 10 rows, lower-case labels with a colon |
| Parts list | header at the bottom | header at the bottom | **header at the top**, No. / Description / Part no. / Qty / Material |
| Counts, chamfers | `4x ⌀9`, `1x45°` | `4x` / `4X ⌀.257` | **`4×⌀9`** (no space), **`1×45°`** |

Content, units and number style come from the ISO vocabulary (mm, decimal
point, ISO 286 fits, ISO 2768); first-angle projection. Drafting symbols the
font lacks (`⌀`, GD&T) come from the Noto symbol fonts, as on the held-out
templates.

## Versions

- Adding a template changes no existing output. `GENERATOR_VERSION` stays
  `0.3.0`, because a bump would invalidate the frozen `p1.0-synthetic-v1`
  lock although every frozen sheet is byte-identical. The acceptance below
  proves that by rebuilding frozen `dev` against its lock.
- `p1.2-select-v1` records the generator version, font hashes and template
  in its lock; a later change to `iso_a3_s1` is a new set version.

## Failure behaviour

- A `selection` template requested for `train` or `test`: refused.
- Text-layer check failure on a selection drawing: `drawing-freeze` stops (as
  for the frozen splits); no partial lock.
- A lock whose entries differ from the set's composition in code: refused.

## Acceptance

- [x] Frozen `p1.0-synthetic-v1` `dev` rebuilds with every hash matching
      its lock after the change.
- [x] For seeds 150 000 – 150 099 of `iso_a3_s1`: records valid, text-layer
      check passes; first-attempt layout rate reported (68 / 100, max 8
      attempts; `iso_a3_h1` had 74 / 100).
- [x] `drawing-generate --template iso_a3_s1 --split train` and
      `--split test` refused; `drawing-train-data` cannot reach it (it uses
      `iso_a3_v1` only).
- [x] Golden seed and 2-seed regeneration byte-identical; mutation tests pass
      on the new template.
- [x] Oracle / empty predictors give the expected extremes on the built set.
- [x] One sheet rendered and looked at.
- [x] Raw 4B and run 1 (and run 2) scored on the set at 2560 px.
- [x] `ruff`, `mypy --strict`, `pytest` pass.

## Decision log

- 2026-11-25 decision: new template group `selection` instead of fresh seeds
  of the `test` held-out templates (owner choice), so the `test` held-out
  score stays a clean measure of unseen layouts.
- 2026-11-25 decision: `GENERATOR_VERSION` not bumped (see "Versions").
- 2026-11-25 result: frozen `p1.0-synthetic-v1` `dev` rebuilt into
  `build/verify-p1.0-dev`, every hash matching its lock. Selection lock
  written (200 entries); `build/benchmarks/p1.2-select` rebuilt from it with
  every hash matching; text layer 200 / 200; oracle critical F1 1.0, empty
  0.0, both schema validity 1.0.
- 2026-11-25 deviation: no trim line. A line 5 mm from the edge left the
  page under the ±2° rotation of level 3 (`iso_a3_s1-0150014`); margins are
  now 25 / 12 mm.
- 2026-11-25 decision: counts printed without a space (`4×⌀9`, new
  `Forms.count_space`, default unchanged). With the space, a monospaced
  font puts 0.6 em between `4× ` and `⌀9` (two PDF text objects, as `⌀`
  comes from a symbol font), above the 0.4 em join limit, so the mutation
  test showed a wrong count going undetected. Widening the join limit after a
  trailing space was tried and rejected: pdfium appends generated spaces,
  and table cells one em apart were then joined (caught by
  `test_font_switch_inside_a_string_is_joined`).
- 2026-11-25 known gap: the text-layer join rule assumes a space narrower
  than about 0.4 em; a future monospaced template must avoid a space
  between a count and a symbol-font glyph, as this one does.
- 2026-11-25 result: scored at 2560 px (`scripts/p1_2_select.sh`,
  `artifacts/p1.2/select/`). Critical F1 [95 % CI]: run 1 0.9965
  [0.993, 0.999], run 2 (vision LoRA) 0.9961 [0.991, 1.000], raw 4B 0.651
  [0.584, 0.708]; schema validity 1.0 / 1.0 / 0.635; absent-field FPR
  0 / 0 / 0.020. On `dev` (seen layout) the same models score 0.9995, 1.000
  and 0.735, so the unseen layout costs the fine-tuned runs about 0.003
  critical F1. The vision LoRA gives no measurable gain; the remaining
  errors are mostly dimensions and occur at every degradation level,
  including level 0.
