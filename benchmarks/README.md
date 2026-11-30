# Benchmarks

Contract: [`docs/specs/p1-0-eval-benchmark.md`](../docs/specs/p1-0-eval-benchmark.md).
Output schema: [`drawing-extraction-v1.schema.json`](../src/drawing_extraction/schemas/drawing-extraction-v1.schema.json).

## Benchmark directory layout

```text
<benchmark-root>/
├── benchmark.json        {"benchmark_version": "...", "schema_version": "drawing-extraction/v1"}
├── manifest.jsonl        one line per sheet: {"sheet_id": "...", "split": "test", "source": "synthetic",
│                          "template_group": "held_out", "degradation_level": 2, "tier": "hard", ...}
├── records/<sheet_id>.json   ground truth, one drawing-extraction/v1 record per sheet
└── sheets/<sheet_id>/        synthetic sheets only
    ├── sheet.pdf             vector render with a real text layer
    ├── sheet.png             8-bit grayscale raster at 200 DPI
    └── meta.json             template, seed, scale, density, hard cases, hashes, versions
```

Synthetic roots are generated, never committed; `benchmark.json` records the
generator version, git commit, command, library versions and font hashes.
Generator contract: [`docs/specs/p1-0-synthetic-generator.md`](../docs/specs/p1-0-synthetic-generator.md).

Every manifest key other than `sheet_id` and `cluster` becomes a metric
breakdown. Sheets with the same `cluster` (a clean sheet and its degraded
twin) are resampled together for confidence intervals.
Predictions are a flat directory of `<sheet_id>.json`.

## Frozen splits

The synthetic part of benchmark `p1.0-synthetic-v1` is frozen in
[`frozen/p1.0-synthetic-v1.lock.json`](frozen/p1.0-synthetic-v1.lock.json):
`dev` 200 sheets, `test` 480 sheets (50 % held-out templates), each drawing
clean and at one degraded level
([spec P1.0d](../docs/specs/p1-0d-frozen-splits.md)). Rebuild a split, with
every hash checked, instead of generating it by hand:

```bash
uv run drawing-build-benchmark --lock benchmarks/frozen/p1.0-synthetic-v1.lock.json \
    --split dev --output /data/p1.0-dev
```

Tune on `dev` only. Score `test` only to report results.

### Human spot-check

30 sheets fixed in code (all templates, both splits, every level) are
reviewed by a person against six questions
([spec P1.0e](../docs/specs/p1-0e-spot-check.md)):

```bash
uv run drawing-spot-check prepare --lock benchmarks/frozen/p1.0-synthetic-v1.lock.json
# open build/spot-check/review.html, answer, press "Save results", then:
uv run drawing-spot-check verify --lock benchmarks/frozen/p1.0-synthetic-v1.lock.json \
    --results benchmarks/spot-check/p1.0-synthetic-v1.results.json
```

`verify` exits 0 only when every sheet is answered and every `no` or `unsure`
has a note and a resolution.

### Human-drafted slice

Real drawings from the openly licensed Zenodo record 10.5281/zenodo.24167336
(CC BY 4.0), screened and split by a fixed seed
([spec P1.0f](../docs/specs/p1-0f-human-slice.md)). The source PDF is fetched
and hash-checked, never committed; screening, labels and the lock
([`frozen/p1.0-human-v1.lock.json`](frozen/p1.0-human-v1.lock.json)) are:

```bash
uv run drawing-human-slice fetch                 # -> build/sources/, sha256 checked
uv run drawing-human-slice lock                  # screening + seeded split -> lock
uv run drawing-human-slice render --split dev --output build/human-dev   # images only
uv run drawing-build-benchmark --lock benchmarks/frozen/p1.0-human-v1.lock.json \
    --split dev --output /data/p1.0-human-dev     # needs every record labelled
```

## Commands

```bash
uv run drawing-eval --benchmark B --predictions P --output artifacts/metrics.json \
    [--split test] [--per-sheet artifacts/per_sheet.jsonl]
uv run drawing-reference-predictor {empty,oracle} --benchmark B --output P
uv run drawing-validate-record path/to/record.json ...
uv run drawing-validate-record --template > new-record.json

# synthetic sheets; seeds must lie in the split's range (dev 100000-199999,
# test 200000-999999). Templates: iso_a3_v1 (seen); iso_a3_h1 and asme_b_h1
# (held out: refused for dev and train)
uv run drawing-generate --output B --split dev --seeds 100000:100100
uv run drawing-generate --output T --split test --template asme_b_h1 --seeds 200000:200100
# degraded variants (spec P1.0c): one row per seed and level, id <sheet_id>-d<L>
uv run drawing-generate --output B --split dev --seeds 100000:100100 --levels 0,1,2,3
# every labelled string must be in the PDF text layer (fails the build otherwise)
uv run drawing-textlayer-check --benchmark B [--cross-check] [--output report.json]
```

The evaluator refuses to run when any ground-truth record is invalid or not
canonical.

## Labelling a human-drafted sheet

1. Start from `drawing-validate-record --template`, or copy
   [`examples/example-record.json`](examples/example-record.json), which shows
   every tolerance type, a chamfer, a thread, GD&T and surface finish.
2. Record **what is printed**, not what you meant:
   - decimals with a point, as printed, keeping trailing zeros
     (`0.020` stays `0.020`); no leading `+`; `-0.013` with an ASCII minus;
   - `±0.1` → `{"type": "symmetric", "value": "0.1"}`;
     `+0.021/0` → `{"type": "deviation", "upper": "0.021", "lower": "0"}`;
     `6.000/6.012` → `{"type": "limits", "max": "6.012", "min": "6.000"}`;
     `Ø20 h6` → `{"kind": "diameter", "nominal": "20", "tolerance": {"type": "fit", "designation": "h6"}}`;
   - `4x Ø6` → `"count": 4`; `1x45°` chamfer → `"nominal": "1", "angle": "45"`;
   - threads: `kind: "thread"`, `nominal` = major diameter,
     `thread_designation` as printed with `x` (`M16x1.5`);
   - GD&T datums in frame order; `diameter_zone: true` when the frame shows `Ø`;
   - anything not on the sheet is `null` or `[]` — never guessed;
   - identical dimensions printed separately are separate items; a surface
     texture requirement shown on several symbols is one item whose `count`
     is the number of symbols;
   - for a limit dimension (`6.012/6.000`) `nominal` is the basic size;
   - inch sheets: `.250` → `"0.250"`, `units: "in"` from the units note, the
     general-tolerance block verbatim, `sheet` as printed (`"1 OF 1"`);
   - the title-block date as ISO `YYYY-MM-DD`.
3. Run `drawing-validate-record` on the file until it prints `ok`.
4. Real drawings: also follow the extra conventions in
   [spec P1.0f](../docs/specs/p1-0f-human-slice.md) ("Labelling") — redacted
   fields, general-tolerance tables, reference dimensions, unscored items.
