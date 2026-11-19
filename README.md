# drawing-extraction-vlm

Local, GPU-efficient extraction of structured engineering data (dimensions,
tolerances, fits, materials, title blocks, BOMs) from 2D technical drawings
with a distilled vision-language model.

**Status:** skeleton. No results yet. See [`docs/roadmap.md`](docs/roadmap.md)
for the gates and acceptance criteria.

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
