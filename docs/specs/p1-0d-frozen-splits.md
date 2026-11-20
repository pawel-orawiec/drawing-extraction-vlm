# Spec P1.0d — frozen synthetic `dev` / `test` splits

**Status:** accepted 2026-11-19 for slice 4.
**Parent:** [`p1-0-eval-benchmark.md`](p1-0-eval-benchmark.md) ("Benchmark
composition", "Controlled degradation"); uses
[P1.0a](p1-0-synthetic-generator.md), [P1.0b](p1-0b-heldout-templates.md),
[P1.0c](p1-0c-degradation.md).

## Problem

Benchmark splits must be frozen and versioned so that every result refers to
exactly the same sheets, and nobody can tune on the test split by
regenerating it differently. Sheet images are large and regenerable; the
frozen definition is small and committed.

## Composition of `p1.0-synthetic-v1` (decided 2026-11-19)

Each **drawing** (template, seed) appears twice: clean (level 0) and at one
degraded level. Within each template, the degraded level of the `i`-th drawing
is `1 + i mod 3`, so levels 1–3 are balanced.

| Split | Template (group) | Seeds | Drawings | Sheets |
|---|---|---|---|---|
| `dev` | `iso_a3_v1` (seen) | 100 000 – 100 099 | 100 | 200 |
| `test` | `iso_a3_v1` (seen) | 300 000 – 300 119 | 120 | 240 |
| `test` | `iso_a3_h1` (held out) | 300 000 – 300 059 | 60 | 120 |
| `test` | `asme_b_h1` (held out) | 300 000 – 300 059 | 60 | 120 |

- `test`: 480 synthetic sheets, **50 % held out** (requirement ≥ 25 %);
  together with ≥ 50 human-drafted sheets (later slice) it reaches the ≥ 500
  gate total. `dev`: 200 synthetic sheets.
- Test seeds start at 300 000: seeds 200 000 – 200 099 were used to develop
  and test the generator and text-layer check, so frozen test drawings are
  fresh.
- `train` is not frozen: any seed ≥ 1 000 000.

## Lock file

`benchmarks/frozen/p1.0-synthetic-v1.lock.json` (committed) holds the
benchmark version, generator version, schema version, the composition rules
above, and one entry per sheet: `sheet_id`, `split`, `template`, `seed`,
`level`, `cluster` and the SHA-256 of record, PDF and PNG. It is written by
`drawing-freeze` (which generates every sheet and runs the text-layer gate)
and is evidence, never hand-edited.

`drawing-build-benchmark --lock L --split S --output B` regenerates one split
into a benchmark root, checks every hash against the lock and fails (exit 1,
nothing reported as success) on any mismatch. `benchmark.json` records the
lock file's SHA-256. One root per split, so a `dev` root never contains test
labels.

Hashes are bound to the pinned environment (`uv.lock`, committed fonts); a
dependency upgrade that changes bytes shows up as a build failure, and needs
a new benchmark version.

## Paired confidence intervals (evaluator change)

A clean sheet and its degraded twin share content, so treating them as
independent would make bootstrap intervals too narrow. The manifest carries
`cluster` (the level-0 `sheet_id`); the bootstrap resamples **clusters**, and
every sheet of a drawn cluster enters with that weight. Sheets without
`cluster` are their own cluster, which reproduces the previous intervals
exactly. `cluster` is not a metric breakdown. Point metrics do not change.
`EVALUATOR_VERSION` 1.0.0 → 1.1.0.

## Acceptance (slice 4)

- [x] The lock lists exactly the composition above (counts, seeds, levels,
      groups); held-out templates appear only in `test`; tested without
      regenerating.
- [x] `drawing-build-benchmark` rebuilds `dev` and `test` with every hash
      matching; one tampered hash makes it fail; a spot-check in `pytest`
      regenerates one entry per template.
- [x] Bootstrap: without `cluster` the report is unchanged (also identical
      to evaluator 1.0.0 on a random count matrix); a benchmark of duplicated
      sheets clustered in pairs gives the same intervals as the undoubled
      benchmark, and narrower ones if the pairing is dropped; `cluster` is
      not a breakdown.
- [x] Text-layer gate, evaluator load and oracle = 1.0 on both built roots.
- [x] `ruff`, `mypy --strict`, `pytest` pass.

Evidence (x86_64 workstation, 12 processes): `drawing-freeze` 83 s; rebuild
`dev` 26 s (200 sheets, 393 MB), `test` 54 s (480 sheets, 940 MB), every
hash matching the lock written by a separate process. Text-layer gate
200 / 200 and 480 / 480; oracle critical F1 1.0; breakdowns `seen` 240 /
`held_out` 240 and levels 0: 240, 1–3: 80 each on `test`.
