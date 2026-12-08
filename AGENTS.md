# Repository instructions — drawing-extraction-vlm

## Source of truth

- Read `docs/roadmap.md` before planning or implementing work. It defines the
  problem, the gates `P1.0`–`P1.4` and `P2.1`–`P2.2`, and their acceptance
  criteria.
- Create or update a focused specification in `docs/specs/` before
  implementing a new subsystem or gate. Record only architecture-changing
  decisions (model family, engine, quantization method, schema) in
  `docs/adr/`.
- Do not silently change accepted gates, metrics, schemas, datasets or
  thresholds. A change to any of them is a spec change first.

## Current scope

Gate `P1.0` is accepted (owner, 2026-12-04; spec P1.0, decision 9): the output schema, normalization rules and
evaluator are implemented; the renderer is decided in `docs/adr/0001`
(reportlab + pypdfium2). The synthetic generator (level-0 renders) and the
text-layer check are implemented per `docs/specs/p1-0-synthetic-generator.md`,
with the seen template `iso_a3_v1` and the held-out templates `iso_a3_h1` and
`asme_b_h1` (inch) per `docs/specs/p1-0b-heldout-templates.md`, and
degradation levels 1–3 per `docs/specs/p1-0c-degradation.md`. The synthetic
`dev`/`test` splits are frozen in `benchmarks/frozen/p1.0-synthetic-v1.lock.json`
per `docs/specs/p1-0d-frozen-splits.md`. The spot-check per
`docs/specs/p1-0e-spot-check.md` is done (2026-11-30, 30/30 sheets pass,
`benchmarks/spot-check/`). The human-drafted slice comes from an openly
licensed set of real drawings per `docs/specs/p1-0f-human-slice.md`
(accepted 2026-11-30) and is labelled and closed (2026-12-04): 80 sheets
(20 `dev`, 60 `test`) in `benchmarks/human/p1.0-human-v1/`, the lock holds
every record hash, and `drawing-build-benchmark` given both locks builds one
combined root per split. Evaluator 1.2.0 ignores whitespace in text
comparisons (spec P1.0, decision 8). `test` runs are now allowed, once per
frozen configuration, on the combined root.
`P1.1` (spec `docs/specs/p1-1-baseline.md`, accepted; models in
`docs/adr/0002-model-family.md`): the prediction harness `drawing-predict`
(ollama teacher, PyTorch BF16 students via `uv run --extra gpu`) and the
timing tool `drawing-latency` are built; the `dev` sweep is done and its
results are in the spec and `artifacts/p1.1/dev/`. On `test` (2026-12-05)
the teacher and the raw 2B, 4B and 9B are scored, and every acceptance box
is met; the raw 9B is the best setup on the 60 real sheets (0.511). `P1.2` (spec `docs/specs/p1-2-finetune.md`, accepted) fine-tunes the
students; the frozen student is Qwen3.5-2B with its LoRA merged (decision
log 2026-11-28), the 4B is the comparison. The gate is met on `test`
(2026-12-05, `artifacts/test/summary.md`); on the 60 real sheets the
student stays well below the teacher. The fine-tuned 4B (merged) is scored
on `test` too: +25.5 pp over the raw 4B, 2.1 pp above the 2B; on real
sheets the raw 4B scores higher than either fine-tuned model. Spec P1.2r (`docs/specs/p1-2r-real-gap.md`, done
2026-12-08) diagnosed the real-sheet gap on `dev` (trailing zeros dropped,
thread classes in fits) and trained a fix with the train-only template
`iso_a3_t1`; scored once on `test` it gains on generated sheets (0.968 vs
0.916) but not on real ones (0.230 vs 0.282). Closed by the owner
(2026-12-08): the frozen student is
unchanged, no further round, training stays synthetic. Next gate:
`P1.4` (publication, spec `docs/specs/p1-4-publication.md`): README,
`LICENSE` (Apache-2.0), `NOTICE.md`, model cards in `docs/model-cards/` and the
unit-economics calculator (`scripts/p1_4_unit_economics.py`, board power from
`scripts/p1_4_power.sh` on `dev`) are done; released publicly on GitHub and Hugging Face
(`Pawora/drawing-extraction-qwen3.5-2b`, `…-w4a16`) on the owner's go-ahead (2026-12-08). `docs/journey.md` is the
plain-language story of the route; update it when a gate part ends.
`P1.3` (spec `docs/specs/p1-3-engine-quant.md`, accepted; engine and
quantization in `docs/adr/0003-engine-and-quantization.md`): PyTorch BF16
vs vLLM BF16 vs vLLM W4A16 on the merged 2B (4B secondary); built and
measured on `dev` (`artifacts/p1.3/`): accuracy passes, throughput and VRAM
miss and are recorded as missed (owner, 2026-11-29); configuration frozen.
On `test` (2026-12-05, cut-off answers scored as wrong and counted, owner
decision) the accuracy criterion is met: E2 loses 0.33 % against E0.
`P2.1` (spec `docs/specs/p2-1-nsys-audit.md`, accepted): Nsight Systems
traces of E2 at C = 1 and 32 and E0 at C = 1 on `dev`, analysed
(`artifacts/p2.1/`): all seven gate points met. C = 32 is GPU-bound
(99.7 % busy), the vision encoder is 59 % of the GPU time; image decode,
tiling and transfer are not a bottleneck.
`P2.2` (spec `docs/specs/p2-2-gpu-kernels.md`, accepted 2026-11-29; roadmap
amended): P2.2a fused image-preparation kernel (PNG decode on CPU threads),
P2.2b INT8 vision-encoder attention served through a vLLM plugin. P2.2b is
built and measured on `dev` (`artifacts/p2.2/`, kernel in
`src/drawing_extraction/kernels/`, plugin entry point in
`plugins/vllm-int8-vitattn/`): all four gate points met; it is opt-in
(`DX_VIT_ATTN=int8`), not part of the frozen configuration; on `test`
(2026-12-05) its accuracy point is met too (0.13 % / 0.20 % loss at C = 1 /
32). P2.2a (kernel `src/drawing_extraction/kernels/image_prep.py`,
bench backend `--engine gpu`) is built and measured on `dev`
(`artifacts/p2.2/prep/`): all three gate points met (bit-exact, 80.8 ms for
8 sheets, 1.75× less GPU-side DRAM traffic in `ncu`); not served (owner,
2026-11-30).

## Specification-driven workflow

For each non-trivial slice:

1. State the problem, inputs, outputs, units, constraints, failure behavior and
   acceptance tests in a small spec.
2. Add reference cases and tests before or together with the implementation.
3. Implement the smallest complete slice.
4. Run the relevant checks.
5. Report what evidence supports the result and what remains unverified.
6. Keep changes small enough to understand from one diff.

Generated files in `artifacts/` are evidence, not hand-authored configuration.
Regenerate them with the owning script and commit the code/input change
together with the artifact. Every artifact records: git commit, platform flag,
GPU/driver/CUDA/library versions, model and adapter identifiers, dataset
version, and the exact command.

## Hard measurement rules

1. **GPU timing.** Every GPU latency or throughput benchmark runs at least 20
   warmup iterations, uses `torch.cuda.Event(enable_timing=True)` or
   `torch.cuda.synchronize()` at measurement boundaries, separates warmup from
   steady state, and reports `p50`, `p95`, `p99` from at least 200 runs (or
   requests, for serving benchmarks). Wall-clock timing of asynchronous GPU
   work without synchronization is invalid.
2. **Numerical parity.** Every custom Triton kernel, compiled engine or
   quantized model has a test comparing its output with the PyTorch BF16/FP16
   reference, reporting maximum absolute error and the change of the final task
   metric over the complete benchmark in `benchmarks/`.
3. **Quantization quality.** An INT8/INT4 (AWQ, GPTQ, Marlin, …) result without
   a task-metric measurement on the validation set has status `unverified` and
   cannot satisfy a gate.
4. **Hardware truth.** Runs on the x86_64 RTX 3090 workstation are marked
   `"platform": "rtx3090_server"`. Ampere SM 8.6 has no native FP8; never claim
   FP8 acceleration from this machine.
5. **Comparisons are like-for-like.** Engines are compared on the same model,
   prompt, image resolution, decoding parameters, output schema and request
   set. State concurrency, batch size and max tokens with every number.

## Data rules

- Every benchmark and training sample has recorded provenance and license
  (`synthetic`, or source URL + license). Samples without a compatible license
  are not committed and not used in published weights.
- No client data, no NDA-protected drawings, no private or employer data.
- Synthetic sheets carry ground truth by construction; the generator and its
  seed are the label source of truth.
- Before using a commercial model as a teacher, record in an ADR that its terms
  permit using outputs to train and publish the student model.
- Benchmark splits are frozen and versioned. Never tune on the test split.

## Validation instead of line-by-line review

Correctness is demonstrated through evidence: frozen reference cases with known
answers, schema validation, exact-match and false-positive metrics, parity
tests, ablations, and profiler traces. Do not claim improvement from a single
run, a cherry-picked example, or a metric computed by the same code path that
produced the labels. State explicitly when an independent oracle is missing.

## Quality gates

Python 3.12 with `uv`. Run before declaring a slice complete:

```bash
uv sync --dev
uv run ruff format --check .
uv run ruff check .
uv run mypy
uv run pytest
```

The schema in `src/drawing_extraction/schemas/` is the single source of the
output contract. Changing it, the normalization rules or any metric definition
is a spec change first and bumps `EVALUATOR_VERSION` (metrics) or the schema
version (records). Do not weaken an evaluator self-test to make a model look
better.
