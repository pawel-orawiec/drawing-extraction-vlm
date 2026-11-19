# Benchmarks

Contract: [`docs/specs/p1-0-eval-benchmark.md`](../docs/specs/p1-0-eval-benchmark.md).
Output schema: [`drawing-extraction-v1.schema.json`](../src/drawing_extraction/schemas/drawing-extraction-v1.schema.json).

## Benchmark directory layout

```text
<benchmark-root>/
├── benchmark.json        {"benchmark_version": "...", "schema_version": "drawing-extraction/v1"}
├── manifest.jsonl        one line per sheet: {"sheet_id": "...", "split": "test", "source": "synthetic",
│                          "template_group": "held_out", "degradation_level": 2, "tier": "hard", ...}
└── records/<sheet_id>.json   ground truth, one drawing-extraction/v1 record per sheet
```

Every manifest key other than `sheet_id` becomes a metric breakdown.
Predictions are a flat directory of `<sheet_id>.json`.

## Commands

```bash
uv run drawing-eval --benchmark B --predictions P --output artifacts/metrics.json \
    [--split test] [--per-sheet artifacts/per_sheet.jsonl]
uv run drawing-reference-predictor {empty,oracle} --benchmark B --output P
uv run drawing-validate-record path/to/record.json ...
uv run drawing-validate-record --template > new-record.json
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
   - the title-block date as ISO `YYYY-MM-DD`.
3. Run `drawing-validate-record` on the file until it prints `ok`.
4. Keep the CAD source next to the record; both are committed.
