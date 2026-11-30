# Spec P1.0f — human-drafted slice from openly licensed drawings

**Status:** accepted 2026-11-30 (owner).
**Parent:** [`p1-0-eval-benchmark.md`](p1-0-eval-benchmark.md) ("Human-drafted
slice", decision 2, acceptance "≥ 50 human-drafted"); roadmap `P1.0`
("openly licensed drawings, synthetic sheets … and original CAD-generated
drawings").

## Problem

Every number so far comes from sheets drawn by our own generator. A model
can score well on them by learning the generator's visual style rather than
learning to read drawings. The parent spec closes this gap with a slice of
human-drafted sheets (≥ 50 `test`, ≥ 20 `dev`), originally drafted by the
project owner in FreeCAD. Drafting 70 sheets needs drafting skill and time the
owner does not have. A search on 2026-11-30 found an openly licensed set of
real human-drafted part drawings that is large enough. This spec replaces
"drafted by the owner" with "taken from that set". It does not change the
counts, the schema, the metrics or how the slice is checked.

## Source

| Field | Value |
|---|---|
| Record | Zenodo `10.5281/zenodo.24167336`, version V1.0, published 2026-11-12 |
| Title | Open Mechanical 3D Models Dataset: 100 Components in STEP/IGES Format |
| File | `1- 100 2D orthographic drawings.pdf`, 100 pages, 35,513,665 bytes |
| Licence | CC BY 4.0. The README says: "Users may employ the dataset for research, commercial applications, machine learning, and generative AI training. Attribution via citation of the associated Zenodo DOI is required" |
| Origin | Undergraduate students' part models and drawings, anonymised by black boxes over names and dates. The README says: "Some drawings may contain errors and these have not been corrected." |

Observed on 2026-11-30, before any labelling:

- 85 pages have a text layer; 15 are raster images only.
- Sheet sizes: 76 A3 landscape, 9 larger custom sheets, 6 A4 landscape, 5 US letter landscape, 2 A2, 2 A3 portrait.
- Content seen on sample pages: dimensions in mm, a general-tolerance table (`X. ±0.5`, `.X ±0.25`, `.XX ±0.125`), threads (`M12x1.5 6g`), fits (`H7`), GD&T frames with datums, and surface texture. Title blocks are partly redacted.

Why this source qualifies:

- **Licence.** It allows redistribution, modification (rasterising, splitting pages) and machine-learning use.
- **Human work.** The sheets are drafted by people, in styles our generator has never produced.
- **Not in pre-training data.** The record was published on 2026-11-12, after every model scored so far was released ([ADR 0002](../adr/0002-model-family.md): the Qwen3.5 students in Feb 2026, the Qwen3.8 teacher in Aug 2026).

The remaining data rules still hold: no employer, client or NDA data. These are student coursework drawings, and anyone who wants to check can see that from the record itself.

What we keep from the record:

- We commit the page number, the SHA-256 of the PDF file, the DOI and the licence.
- We do **not** commit the PDF itself. A fetch command downloads it from Zenodo and refuses to continue if the hash differs. This matches the synthetic part of the benchmark, whose sheets are rebuilt from a lock rather than stored in git.
- The STEP/IGES models, flashcards and marking files in the record are not used.

## Screening (all 100 pages, before any split)

Each page is screened once, before split assignment and before any labelling.
A page is **excluded** when any of these hold:

1. **Personal data.** It shows a personal name, signature, student number or similar personal data that the redaction missed.
2. **More than one part.** It dimensions more than one part, which the parent spec puts out of scope.
3. **Unreadable.** A printed value that the schema covers cannot be read with certainty on the reference raster (below).
4. **Nothing to score.** It has no item the schema can score: no dimension, GD&T frame, datum or surface-texture symbol.

The screening result is committed as one line per page:

- the page number;
- `eligible` or `excluded`;
- for excluded pages, the rule that applies and a one-line reason.

Screening looks only at the sheet. It never looks at labels or model output.

## Splits (fixed in code)

1. **Order.** The eligible pages are shuffled with `random.Random`, seeded with the SHA-256 of `"p1.0-human-v1:split"`.
2. **Assignment.**
   - The first 20 pages in that order go to `dev`.
   - The next 60 pages go to `test`.
   - Any pages left over are the **reserve**, in the same order.
3. **Why 60 for `test`.** The gate needs ≥ 50. The extra 10 cover sheets that turn out to be unlabellable.
4. **Replacements.**
   - A `dev` or `test` sheet dropped during labelling (screening rule 3 found late) is replaced by the next reserve sheet in order.
   - Each drop and replacement is recorded in the decision log.
   - If the reserve runs out before `test` has 50 sheets, labelling stops and the owner is asked.
5. **The reserve is unused.** Reserve sheets enter no split, are not used for training, and are not looked at for tuning. Using them for anything is a spec change.
6. **Freeze.** The lock `benchmarks/frozen/p1.0-human-v1.lock.json` records, for each sheet:
   - the sheet id `human-zenodo24167336-pNNN`;
   - its split;
   - its page number;
   - the SHA-256 of its rendered PNG;
   - the SHA-256 of its record.

   It also records the PDF hash, the DOI, the licence, the seed string, the screening table, and the renderer and library versions.

## Rendering

Each page becomes an 8-bit grayscale PNG at 200 DPI. It is rendered by `pypdfium2`, the same renderer and DPI as the synthetic sheets.

- Pages that are raster-only are rendered the same way and keep their own resolution limits.
- **No degradation is added.** Every human sheet is level 0. Real scans would be a different slice.
- When the PDF holds a text layer, the page is also kept as a single-page PDF in the build output, for the text-layer check. It is regenerated, not committed.

Manifest keys follow `benchmarks/README.md`:

- `source: "human"`
- `template_group: "held_out"` (no layout from this set appears in `train` or `dev` synthetic data)
- `degradation_level: 0`
- `text_layer: true|false`

Because every manifest key is a metric breakdown, results are reported for human versus synthetic sheets, and for human sheets with and without a text layer.

## Labelling

Records use the unchanged schema `drawing-extraction/v1` and the rules in `benchmarks/README.md` ("Labelling a human-drafted sheet"). Real drawings need these additional conventions. Each one labels what is printed and never guesses.

1. **Redacted or placeholder fields are absent.** A title-block field covered by a black box is `null`, and so is a template placeholder the drafter never filled in (for example `< >` or `<Next assembly>`).
2. **Material and units** are taken from wherever the sheet states them:
   - from the title block or a general note, as printed (`Material: Grey Cast Iron (grade 60)` gives `"Grey Cast Iron (grade 60)"`);
   - `units: "mm"` comes from a note such as "DIMENSIONS ARE IN MILLIMETRES".
3. **General tolerance.**
   - A general-tolerance block is labelled verbatim with whitespace collapsed, as for inch sheets (decision 7). Example: `"X. ±0.5 .X ±0.25 .XX ±0.125"`. The angle row counts as part of the block.
   - A standard reference is labelled as printed (`"ISO 2768-mK"`).
   - Dimensions covered only by the general tolerance have `tolerance: null`.
4. **Reference and annotated dimensions.**
   - A dimension in parentheses, or one with a footnote marker (`(r2)`, `17.00 (s)*`), is still a dimension. Only its numeric value is labelled, with no tolerance.
   - View labels (`A-A (3:1)`) and view scales are not dimensions.
   - `title_block.scale` is the scale printed in the title block only.
5. **Values with no parameter.**
   - A surface-texture value printed without a parameter (title-block cell `SURFACE FINISH 3.2`) is **not** labelled, because the schema requires `Ra` or `Rz`. It goes on the sheet's `unscored` list instead.
   - The same applies to anything else the schema cannot express exactly.
   - The evaluator does not see this list. The number of sheets with such items is reported with the results, because a model that answers `Ra 3.2` there is scored as a false positive.
6. **Drafting errors** (duplicated or inconsistent dimensions) are labelled as printed. The benchmark measures reading, not checking the design.

**Labelling method: model-assisted, owner-verified.** The owner is not a drafting specialist, so the method mirrors the spot-check decision in [P1.0e](p1-0e-spot-check.md).

1. **Pre-label.** Claude (Opus 5.5), which is not a model scored on this benchmark, writes a pre-label for each `dev`/`test` sheet. It works from the rendered image alone, never from the PDF text layer.
2. **Verify.** The owner checks every pre-labelled item against the sheet in a review page, the same kind of page as the spot-check, and corrects, adds or removes items. The owner is the labeller of record.
3. **Independent re-entry.** The re-entry sample is:
   - every sheet without a text layer;
   - plus sheets drawn with the seed `"p1.0-human-v1:reentry"` until ≥ 20 % of `dev`+`test` is covered.

   The owner labels each sample sheet from scratch, without the pre-label or the verified record. Every difference from the verified record is resolved item by item and written down.
4. **Text-layer check.** For every sheet with a text layer, every labelled string must occur in the page's text layer. The check is `drawing-textlayer-check`, with needles adapted where real CAD exports split or rotate text.
   - A miss is either a label error, which is fixed, or a text-layer quirk, which is written down with the needle and the reason.
   - No miss may stay unresolved.

## Interface

- `drawing-human-slice fetch` downloads the PDF to `build/sources/`, which git ignores, and checks its SHA-256.
- `drawing-human-slice split` runs the screening table through the split rule and writes the lock.
  - The split rule is tested without rendering: the same input always gives the same split.
- `drawing-build-benchmark --lock benchmarks/frozen/p1.0-human-v1.lock.json --split S --output B` builds the human part of a split.
  - It renders the PNGs, checks every hash, and copies the records.
  - Combined with the synthetic lock, it builds one root for the evaluator.
- Committed under `benchmarks/human/p1.0-human-v1/`:
  - `screening.jsonl`;
  - `records/<sheet_id>.json`;
  - `unscored/<sheet_id>.json`;
  - `reentry/<sheet_id>.json`;
  - `resolutions.jsonl` (re-entry differences and text-layer misses);
  - `review-results.json`;
  - `NOTICE.md` (DOI, authorship as stated in the record, licence, and the changes made: page split, rasterised).

## Effect on earlier results

`dev` results already recorded (`P1.1`–`P2.2`) were measured on `p1.0-synthetic-v1` and stay labelled with that benchmark version. Human-slice `dev` results are reported separately when they are run. `test` is first scored after `P1.0` is accepted, as before.

## Acceptance

- [x] Screening of all 100 pages committed; every exclusion names its rule.
- [x] The split rule is deterministic, tested without rendering, and gives
      20 `dev` and 60 `test` sheets, or fewer only through recorded drops with
      `test` ≥ 50.
- [x] `fetch` refuses a PDF whose hash differs; `build` reproduces every PNG
      hash in the lock.
- [ ] Every human record validates against `drawing-extraction/v1` and is
      canonical.
- [ ] Owner review of every `dev`/`test` sheet committed.
- [ ] Re-entry covers ≥ 20 % of `dev`+`test` and every sheet without a text
      layer; zero unresolved differences.
- [ ] Text-layer check passes, or every miss has a written resolution, for
      every sheet with a text layer.
- [ ] `NOTICE.md` carries the attribution CC BY 4.0 requires.
- [ ] `ruff`, `mypy --strict` and `pytest` pass.

## Known gaps

- **One source, one style.** All sheets come from one course, probably drafted in one CAD tool. A good score here shows transfer to *one* real human style, not to drawings in general.
- **Shared mistakes.** A pre-labelling model can misread a sheet the same way the models we score do. The owner's check and the unassisted re-entry guard against this. The text-layer check catches a misread value but not a value given to the wrong feature. Raster-only sheets have no text-layer check, so re-entry covers all of them.
- **Mostly ISO/mm.** No inch drawings were seen, so the ASME/inch held-out result stays synthetic-only.
- **Exposure is not permanent.** Models released after 2026-11-12 may have seen the record. Any result on this slice for such a model is flagged "possible exposure".
- **Small sample.** 60 `test` sheets give wide confidence intervals. The slice tells us whether results transfer; it cannot rank models that are close.

## Decision log

- 2026-11-30 decision (owner): the human-drafted slice comes from the openly licensed Zenodo record 10.5281/zenodo.24167336 (CC BY 4.0) instead of owner-drafted FreeCAD sheets. Why: a search of openly licensed sources (NIST PMI test cases: 11 sheets, public since 2015; MechAtlas: industrial origin unclear; AS1100 set: title-block faults only; open-hardware projects: few sheets, licences missing) found only this record large enough, licensed for ML use and published after the scored models' release dates. Drafting 70 sheets would need skills the owner does not yet have.
- 2026-11-30 decision (owner): spec accepted as written, including 60 `test`
  sheets, the source PDF fetched rather than committed, and model-assisted
  labelling verified by the owner.
- 2026-11-30 result: screening of all 100 pages (Claude, Opus 5.5, from
  the rendered pages and their text layers): 96 eligible, 4 excluded:
  page 2 (rule 3, low-resolution raster), pages 16, 22, 28 (rule 2, several
  parts dimensioned). No visible personal data; the text layers hold only a
  course code and a logo file name besides drawing content. Pages 58 and 65
  (two-item assemblies with a parts list) stay eligible: the parent spec
  keeps assemblies with a BOM table in scope. Lock written: 20 `dev`, 60
  `test`, 16 reserve; 13 `dev`/`test` sheets are raster-only, so re-entry
  is those 13 plus 3 seeded sheets (16 = 20 % of 80). Re-running `lock`
  reproduces the file byte for byte.
