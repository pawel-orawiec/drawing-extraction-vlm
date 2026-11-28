# drawing-extraction-vlm

Local, GPU-efficient extraction of structured engineering data (dimensions,
tolerances, fits, materials, title blocks, BOMs) from 2D technical drawings
with a distilled vision-language model.

**Status:** gates `P1.0`–`P1.2` built and measured on `dev`; `test` runs
pending. The route so far, with results and what went wrong:
[`docs/journey.md`](docs/journey.md). Gates and acceptance criteria:
[`docs/roadmap.md`](docs/roadmap.md).

## Layout

| Path | Purpose |
|---|---|
| `docs/specs/` | Small contracts per gate |
| `docs/adr/` | Architecture decisions |
| `benchmarks/` | Frozen evaluation sets and metric scripts |
| `profiling/` | Nsight Systems / Nsight Compute scripts and report parsers |
| `src/` | Data generation, training, serving, kernels |
| `tests/` | Schema, parity and latency tests |
| `artifacts/` | Generated, versioned metric tables, charts and traces |
