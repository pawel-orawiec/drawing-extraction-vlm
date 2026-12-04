# Spec P1.0f — human-drafted slice from openly licensed drawings

**Status:** accepted 2026-11-30 (owner); labelling method amended and
accepted 2026-11-30 (owner).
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
   - A general-tolerance block is labelled verbatim with whitespace collapsed, as for inch sheets (decision 7): its value cells in reading order (left to right, then top to bottom), headers ("TOLERANCES ARE", "DECIMALS", "ANGLES") left out, symbols as printed (`+/-` stays `+/-`). Example: `"X. +/- 0.5 X. +/- 0.5 .X +/- 0.25 .XX +/- 0.125"`. The angle cells count as part of the block. A standard reference and a table on the same sheet are both given, in reading order.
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
6. **Other tables of values** (hole tables, pattern tables, revision tables) are not dimensions. Each one goes on the sheet's `unscored` list.
7. **Drafting errors** (duplicated or inconsistent dimensions) are labelled as printed. The benchmark measures reading, not checking the design.

**Labelling method: two independent models, owner adjudicates** (amended
2026-11-30; it replaces the owner verifying every item). The owner is not a
drafting specialist and has limited time, so a second model checks the first
model's labels, and the owner decides only where the two models disagree and
on a random sample.

1. **Label A (Claude).** Claude (Opus 5.5) labels each `dev`/`test` sheet.
2. **Label B (GPT).** An OpenAI GPT model labels the same sheet independently, run through the Codex CLI (`codex exec`, read-only sandbox, image attached). It never sees label A.
   - The exact model id and CLI version are recorded with every label.
3. **What both labellers see.** Both get the same inputs:
   - the rendered PNG of the sheet;
   - the same written instructions, which are the schema plus the labelling rules above and in `benchmarks/README.md`.

   Neither sees the PDF text layer, so the text-layer check stays independent of both.
4. **Compare.** A script compares A and B after canonical normalization, with the evaluator's own rules:
   - list fields as whole items, by multiset;
   - title-block fields exactly.
5. **Accept.** An item that A and B agree on is accepted, provided the text layer also confirms it on sheets that have one (step 7).
6. **Owner adjudication.** Every disagreement goes to the owner in a review page. The page shows the crop of the sheet around the item, label A's answer, label B's answer, and the option to type the correct value. Disagreements include:
   - an item that only one labeller listed;
   - a field where the two values differ;
   - an agreed item that the text layer does not confirm.

   Each decision is committed with a short reason.
7. **Text-layer check.** For every sheet with a text layer, every labelled string must occur in the page's text layer, checked with `drawing-textlayer-check`. Needles may be adapted where real CAD exports split or rotate text.
   - A miss is either a label error, which goes to adjudication, or a text-layer quirk, which is written down with the needle and the reason.
   - No miss may stay unresolved.
8. **Owner sample check.** This measures how often an item both models agreed on is still wrong.
   - **Sample.** 10 sheets drawn with the seed `"p1.0-human-v1:owner-check"`: 5 of the raster-only sheets and 5 sheets with a text layer.
   - **Check** (amended 2026-12-03, owner decision). Three models check every line of the final record of each sample sheet against the sheet: Claude Opus 5.5, GPT `gpt-6.2-sol` and Gemini 4 Neon, all at medium effort (`drawing-human-label check`).
     - Each runs in a fresh directory holding only the sheet images. It gets the numbered label lines, the list of things deliberately not labelled, the labelling instructions and the owner rules.
     - Each gives every line a verdict (`correct`, `wrong` or `unsure`) and lists the printed items it finds missing.
     - The owner then checks against the drawing every line that any checker did not call `correct`, and every claimed missing item.
     - A line all three call `correct` is accepted without the owner.
   - **If an error turns up.** An error is a label line the owner confirms wrong, or a missing item the owner confirms. Any error found in an agreed item is fixed, and 10 more seeded sheets are checked. A second error in an agreed item stops the method: the owner then reviews every remaining sheet in full.

**Terms.** The labels are evaluation data, nothing more:

- GPT output never enters training data, and neither do any `dev`/`test` labels. Training stays synthetic (`P1.2`).
- OpenAI's terms forbid using output to develop models that compete with OpenAI. Before the first GPT call, the current clause and the account type are checked, and the result is recorded in the decision log with a quote.
- The drawings sent to OpenAI are the public CC BY 4.0 pages. No other data is sent.

## Interface

- `drawing-human-slice fetch` downloads the PDF to `build/sources/`, which git ignores, and checks its SHA-256.
- `drawing-human-slice lock` runs the screening table through the split rule and writes the lock.
  - The split rule is tested without rendering: the same input always gives the same split.
- `drawing-human-label` runs the labelling method: `images` (overview plus overlapping full-resolution tiles, the same for both labellers), `claude` (wraps label A), `gpt` (runs label B through `codex exec`; refuses to run before label A exists, and refuses an answer if the model ran any command), `compare` (canonical item-by-item comparison and the adapted text-layer check of the agreed items).
- `drawing-build-benchmark --lock benchmarks/frozen/p1.0-human-v1.lock.json --split S --output B` builds the human part of a split.
  - It renders the PNGs, checks every hash, and copies the records.
  - Given both locks (`--lock` twice: synthetic, then human), it builds each part with its own hash checks and combines them into one root for the evaluator (`benchmark_version` `p1.0-synthetic-v1+p1.0-human-v1`).
- Committed under `benchmarks/human/p1.0-human-v1/`:
  - `screening.jsonl`;
  - `records/<sheet_id>.json`;
  - `unscored/<sheet_id>.json`;
  - `labels/claude/<sheet_id>.json` and `labels/gpt/<sheet_id>.json` (raw
    labels A and B, with model id and run metadata);
  - `adjudication.jsonl` (each disagreement, the owner's decision and reason);
  - `textlayer-resolutions.jsonl` (text-layer misses and how each was resolved);
  - `owner-check.json` (the sample check results);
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
- [x] Every human record validates against `drawing-extraction/v1` and is
      canonical.
- [x] Labels A (Claude) and B (GPT) committed for every `dev`/`test` sheet,
      each with its model id; the OpenAI terms check is in the decision log.
- [x] Every disagreement is adjudicated by the owner with a reason; none is
      open.
- [x] Owner sample check committed: zero errors in agreed items on 10 sheets,
      or the extension/full review rule applied and passed.
- [x] Text-layer check passes, or every miss has a written resolution, for
      every sheet with a text layer.
- [x] `NOTICE.md` carries the attribution CC BY 4.0 requires.
- [x] `ruff`, `mypy --strict` and `pytest` pass.

## Known gaps

- **One source, one style.** All sheets come from one course, probably drafted in one CAD tool. A good score here shows transfer to *one* real human style, not to drawings in general.
- **Shared mistakes.** Two labelling models can misread a sheet the same way, and the same way as the models we score. When they agree, no person looks at the item unless it falls in the sample check. The text-layer check catches a misread value, but not a value given to the wrong feature, and it does not exist for the 13 raster-only sheets. That is why the sample check takes half its sheets from those. Ten sheets with no error bound the per-sheet rate of agreed-item errors only loosely (below about 26 % at 95 % confidence). The benchmark card states the method as it is: "two independent models, text-layer check, owner adjudication and sample check". It does not claim the slice is human-labelled.
- **Shared instructions.** Both labellers follow instructions written by Claude, so an error in the instructions would affect both. The owner sample check is the guard against this.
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
- 2026-11-30 decision (owner, amendment accepted): the labelling method
  changes from "owner verifies every item + 20 % unassisted re-entry" to
  "Claude and a GPT model label independently, owner adjudicates
  disagreements and checks a 10-sheet sample". Why: about 11 h of
  owner checking for a non-specialist; an independent model family
  gives the second, independent label at a fraction of that, and the
  human decisions stay where they are needed. GPT rather than Gemini:
  owner's choice.
- 2026-11-30 result: the lock's re-entry sample is replaced by the owner
  sample check (`owner_check_pages`, key `p1.0-human-v1:owner-check`):
  first round pages 1, 24, 31, 39, 44, 77, 81, 86, 91, 93; extension
  7, 20, 36, 62, 72, 78, 79, 89, 90, 92 (5 raster-only + 5 text-layer
  each). Split and PNG hashes unchanged; no labels existed yet.
- 2026-11-30 finding: OpenAI terms check before the first GPT call. The
  Codex CLI is signed in with a personal ChatGPT plan, so the (Europe)
  Terms of Use apply (page "Updated: January 16, 2026"; the business
  terms cover API, Enterprise and Business only). Output ownership: "you
  (a) retain your ownership rights in Input and (b) own the Output". The
  only output restriction relevant here: "Using Output to develop models
  that compete with OpenAI." No clause mentions evaluation or
  benchmarking. Our use: GPT output becomes benchmark labels only, never
  training data. Open point, not a legal opinion: `dev` results guide
  choices about our own small extraction model, so GPT-derived `dev`
  labels touch its development indirectly; the owner was told.
- 2026-11-30 decision (Claude, clarification before any label B run;
  owner told): two labelling conventions made exact so the two labellers
  can agree: the general-tolerance table is read cell by cell in reading
  order without headers, symbols as printed (the earlier example used
  `±` where the sheets print `+/-`); other tables of values (hole and
  pattern tables) go on the `unscored` list. The shared instructions are
  `benchmarks/human/p1.0-human-v1/labelling-instructions.md`. Why: the
  first trial sheet (page 6) has both, and the old wording allowed
  several readings.
- 2026-11-30 result: labelling tooling built; label B is `gpt-6.2-sol`,
  effort `high`, Codex CLI 0.172.0, read-only sandbox in an empty
  directory, zero commands allowed. The text-layer check confirms `units`
  by the printed units word and the general-tolerance table token by
  token, since a CAD table cell is its own text object; every other
  needle is unchanged. Trial sheet page 6: labels A and B agree on all 16
  items, no disagreement, text-layer check clean.
- 2026-11-30 deviation: `drawing-human-label compare` accepts a label B
  that is not a valid record. Label A must still be valid, and so must
  the agreed record. Six GPT labels (pages 12, 27, 29, 70, 95, 96) put a
  thread's tolerance class (`6H`, `6g`) in `tolerance` as a fit, which
  the schema's ISO 286 pattern rejects. An invalid item can never equal a
  valid one, so it reaches the owner as a disagreement (step 6) and is
  never agreed (why: discarding or re-running those labels would hide a
  real difference in reading; re-running with a hint would weaken label
  B's independence).
- 2026-11-30 result: `dev` labels A and B are written for all 20 sheets.
  634 items agreed. 20 disagreement entries:
  - 16 entries are 8 thread callouts read two ways (A: the class stays in
    `thread_designation` as printed, `"M8x1.00 6H"`; B: the class as a
    fit);
  - page 70: B has a third `R5.00`;
  - page 77: one runout frame, circular (A) vs total (B);
  - page 93: B also labels the `Ø112.00` of the PCD text.

  The text-layer check of the agreed items gives 14 misses, all recorded
  as text-layer quirks in `textlayer-resolutions.jsonl`:
  - GD&T symbols are drawn as graphics;
  - surface texture is printed value-first (`0.8 Ra`);
  - `Ø` is a separate text object, or a comma is attached (`Ø12,`);
  - the count is printed after the value (`Ø6.00 x 20 Thru`);
  - the fit is in parentheses (`(H7)`).
- 2026-11-30 question: where does a thread's tolerance class (`6H`, `6g`)
  go? Either it stays in `thread_designation` as printed (label A), or
  the designation stops at the pitch and the class goes to `unscored`.
  The schema cannot hold it as a fit. One owner decision settles all 8
  thread disagreements.
- 2026-11-30 decision (owner): a thread's tolerance class (`6H`, `6g`)
  stays in `thread_designation` as printed (`"M8x1.00 6H"`). This settles
  the 8 thread disagreements (16 entries) in favour of label A; they are
  recorded in `adjudication.jsonl`. Labelling instructions get this rule
  before the `test` split is labelled (why: nothing printed is lost, and
  the schema's fit field cannot hold an ISO 965 thread class).
- 2026-11-30 correction: the thread disagreements are 8 callouts (16
  entries), not 9 (18) as first written in the result and question lines
  above, which are now corrected. The other 4 entries are the 3 real
  differences (the runout frame counts twice: once per side).
- 2026-11-30 decision (owner): the remaining 3 differences (4 entries)
  are settled in favour of label A. They were decided on a review page
  that showed the sheet crop and both readings:
  - page 70: two drawn `R5.00` dimensions; the `R5.00` in the notes is
    text;
  - page 77: one arrow, so circular runout;
  - page 93: a diameter repeated inside a hole note (`Ø112.00 PCD`) is
    note text and goes to `unscored`; only the drawn dimension counts.

  All 20 disagreement entries of the `dev` comparison are now in
  `adjudication.jsonl`. Before the `test` split is labelled, the
  labelling instructions get two rules: the thread-class rule and the
  hole-note diameter rule (why: both readings were defensible under the
  current text, so the rule must be explicit for both labellers).
- 2026-11-30 result: `drawing-human-label finalize` writes the final
  `records/` and `unscored/` of the 20 `dev` sheets: the agreed items
  plus the owner's decisions, 643 items. Every disagreement must have
  exactly one decision and every decision must match one; each record
  passes the canonical ground-truth check. `unscored/` keeps both
  labellers' lists, attributed.
- 2026-11-30 decision: the owner sample check runs per split. The first
  round's pages are fixed by the lock: 44, 77 and 93 are `dev` and are
  checked now. Pages 1, 24, 31, 39, 81, 86 and 91 are `test` and are
  checked once their labels are final (why: a sample page can only be
  checked against a final record; the sample itself is unchanged).
- 2026-12-03 deviation (owner decision): the owner sample check (step 8)
  is done by three model checkers plus the owner. Claude Opus 5.5,
  `gpt-6.2-sol` and Gemini 4 Neon check every line of each sample sheet
  at medium effort. The owner reviews only the lines that any checker
  did not call correct, and every claimed missing item. Why: the owner
  is not confident of checking about 60 lines per sheet by eye after
  work; a targeted list is checked more reliably.

  Known limit: Opus and Sol are the models that made labels A and B, so
  they can repeat the same misreading. Neon is the only new model family.
  The benchmark card states the check as "three-model check, owner
  review of the flagged lines", not as an owner check of every item.
- 2026-12-03 finding: Gemini terms, before the first Neon call. Neon
  runs through the Antigravity CLI on a personal Google account.

  The Antigravity terms say that Google uses Interactions to evaluate
  and improve its products. Sibling Google AI terms (Gemini API) bar
  using the services to develop models that compete with them. This
  check was a search only; the exact current Antigravity clause was
  not read.

  Our use: Neon sees only the public CC BY 4.0 pages and our labels. Its
  output is check verdicts that the owner reviews. It never enters
  labels or training data.
- 2026-12-03 result: three-model check of the `dev` sample pages 44, 77
  and 93 (98 lines), in `checks/<checker>/`. Opus and Neon call every
  line correct and find nothing missing. Sol calls one line wrong: page
  77 line 38, the runout frame. Sol reads it as total runout, as label B
  did; the owner decided it as circular runout on 2026-11-30. No checker
  claims a missing item. The only line for the owner is that frame.

  How thorough each check was:
  - Opus at medium effort opened only 2 of the 7 images on page 44 (its
    own note). It read the rest from the scaled-down overview.
  - Neon gives no notes. Its input token count (35k to 42k per sheet)
    suggests it opened the images, but which ones is not recorded.
- 2026-12-03 decision (owner): agreement of all three model checkers is
  accepted as complete evidence for a line; the owner looks only at the
  rest. Page 77 line 38 (the one line not agreed) was already decided by
  the owner on 2026-11-30 as circular runout; that decision counts as its
  check. Result for the `dev` part of the first round (pages 44, 77, 93):
  zero errors in agreed items, recorded in `owner-check.json`. The `test`
  pages of the round (1, 24, 31, 39, 81, 86, 91) follow once their labels
  are final.
- 2026-12-03 decision: Plan Brief `p1-0f-test` approved by the owner
  with both choices.
  1. For `test`, label A runs headless: `drawing-human-label claude
     --headless` starts a fresh `claude -p` process per sheet
     (`claude-opus-5-5`, effort high, Read tool only, an empty directory
     holding only the images). The model is the same as on `dev`; on
     `dev`, label A was written inside a session.
  2. The owner's review page shows Gemini Neon's reading of each
     disagreement as a hint; the owner still decides each one.

  The labelling instructions gain the two owner rules (thread class;
  values in notes). Their hash changes from `c32be6f48a4a…` to `c7d51a223018…`;
  the `dev` labels keep the hash they were made with. Label A's prompt
  starts with a short preface naming the image files and the Read tool,
  since Claude Code sees images only by opening the files. Label B's
  prompt is unchanged.
- 2026-12-03 result: trial of headless label A on `test` pages 1, 3 and
  78 (two with a text layer, one raster-only). All three labels are
  valid, and each process opened all 7 images (9 turns). Labels A and B
  agree on 91 items; the 2 disagreement entries are one runout frame on
  page 78 (A circular, B total, as on `dev` page 77). Text-layer misses:
  page 3, `M4x0.7 6H` and 2× `M14x2 6H`. The text layer prints them as
  `4x M4x0.7 6H x 8.00/8.00`: the needle refuses a designation followed
  by `x <number>` (meant to stop `M4` matching `M4x0.7`), and here that
  number is the thread depth. This is a quirk.
  The remaining 57 sheets start.
- 2026-12-03 result: the `test` labelling run finished 44 of 60 sheets,
  each with both labels A and B; 16 sheets have no valid label A. Label A
  (`claude -p`) failed with an empty error from about 17:56 onwards,
  most likely the Claude usage limit; one answer was not JSON. Label B
  ran only where label A existed. The run is paused: a usage limit is on
  the Plan Brief's stop-and-ask list.
- 2026-12-03 result: after the usage limit reset, the 16 unfinished
  `test` sheets were re-run. All 60 `test` sheets now have labels A and
  B. Label A on pages 23 and 25 is invalid twice, so these 2 pages wait
  for the owner (the brief's stop-and-ask rule). Both labellers write a
  zero lower deviation as `-0.000` on the same dimensions; the evaluator
  normalizes negative zero to zero, so ground truth must hold `0.000`.

  The comparison of the other 58 sheets gives 1692 agreed items and 26
  disagreement entries. Of the 41 text-layer misses, 37 are recorded as
  quirks: threads followed by their depth, counts written as words
  ("6 HOLES", "5 off"), symbols drawn as graphics, value-first
  roughness, a fit in parentheses, a double space. The other 4 go to the
  owner:
  - page 39: three `R6.00`, the text shows two;
  - page 40: three `Ø12.00`, the text shows one;
  - pages 51 and 100: the title is not in the text layer at all.
- 2026-12-03 decision: `drawing-human-label hint` asks Neon (medium
  effort) about each owner question of a sheet. It runs in a fresh
  directory with the images only and answers what is printed, which
  label matches, and where. The answers are stored in `hints/` and shown
  on the review page; they never decide anything.
- 2026-12-03 result: Neon answered all 30 owner questions on 21 `test`
  sheets, 4 sheets at a time. The answers are in `hints/` and are shown on
  the owner's review page. They are hints only and never enter the
  records or training data.
- 2026-12-03 decision (owner): on `test` pages 23 and 25 both labellers
  wrote a zero lower deviation as `-0.000`. It is rewritten to `0.000` in
  both labels; each label's `run.post_edit` lists the changed paths. The
  evaluator normalizes negative zero the same way.

  Compare of all 60 `test` sheets: 1806 agreed items and 42 disagreement
  entries. Four more text-layer misses are quirks (graphic GD&T symbols,
  threads followed by their depth). The owner review page holds 46
  questions on 23 sheets, each with a Neon hint.
- 2026-12-03 question: one spelling question covers 20 of the 42
  disagreement entries (pages 23, 80, 84). Label A writes thread
  designations without spaces and with a lowercase `x`; label B copies
  the spacing and case as printed. `normalize_thread` keeps spaces, so
  the two spellings score as different strings. The owner decides it on
  the review page; making the normalization ignore spaces would be an
  evaluator change, so it is not done here.
- 2026-12-04 result: the owner decided all 31 questions on the `test`
  review page, which had the Neon hints. Pairs of A-only and B-only items
  of one field were shown as one question. 42 adjudication entries cover
  all 42 disagreement entries. The owner confirmed the 4 text-layer
  misses (pages 39, 40, 51, 100) as correct labels, recorded in
  `textlayer-resolutions.jsonl`. `finalize` wrote the 60 `test` records;
  all are canonical ground truth.
- 2026-12-04 decision (owner): spacing is not a reading error. The
  evaluator 1.2.0 comparison ignores whitespace in all text, and in
  thread designations also `x`/`X` and the dash before the class (spec
  P1.0, decision 8). The `test` records keep the spelling the owner chose,
  which is no longer consistent across pages (pages 23 and 80 use label
  A's style, page 84 label B's) and no longer matters for scoring.
- 2026-12-04 result: three-model check (Opus, Sol, Neon at medium
  effort) of the final records of `test` pages 1, 24, 31, 39, 81, 86
  and 91. All three call 205 of 208 lines correct; no checker claims a
  missing item. The owner decided the 3 flagged lines, all correct:
  - page 81 title `Uprignt`: the drafter's typo, as printed (flagged by
    Sol).
  - page 86 `ISO 2768-mK (UOS)`: flagged by Opus and Sol. Both were misled
    by a stale unscored note from label A saying "(UOS)" was left out.
    The owner removed it on pages 86 and 91; a re-run of `finalize` would
    bring it back.
  - page 91 `Ra 3.2`: flagged by Opus. The title-block cell
    "SURFACE FINISH: Ra 3.2 µm (N8)" carries `Ra`. It is labelled
    (count 1) on all 20 sheets with this cell; the cell without `Ra` is
    never labelled (56 sheets).

  The sample check is complete: 10 sheets, 0 errors in agreed items
  (`owner-check.json`). Limit: Opus used only 2 turns on pages 24 and 31,
  so it opened few of the tiles there. Sol and Neon do not report which
  images they opened.
- 2026-12-04 decision (owner): the lock is regenerated with
  `drawing-human-slice lock` to fill in the 80 record hashes, which were
  empty because the records did not exist yet at freeze. A diff against
  the previous lock shows that nothing else changed: the same sheets,
  splits, page numbers and PNG hashes, and the same top-level fields.
- 2026-12-04 result: `drawing-build-benchmark` accepts `--lock` twice. It
  builds the synthetic and the human part of a split, each checked
  against its own lock, and combines them (`combine_benchmarks`, tested).
  Combined `dev`: 220 sheets (200 synthetic + 20 human). Combined `test`:
  540 sheets (480 synthetic + 60 human). `NOTICE.md` names the source, its creator as stated
  in the Zenodo record, the licence and the changes made. Every
  acceptance box is ticked; P1.0f is closed.
