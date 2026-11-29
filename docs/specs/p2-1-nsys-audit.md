# Spec P2.1 — Nsight Systems bottleneck audit

**Status:** accepted 2026-11-29 (owner, Q1–Q3 answered as proposed).
Unattended GPU runs still need an approved Plan Brief.
**Parent:** [`docs/roadmap.md`](../roadmap.md) gate `P2.1`; the served
configuration is the one frozen in [`p1-3-engine-quant.md`](p1-3-engine-quant.md)
(decision log 2026-11-29). It feeds gate `P2.2`.

## Problem

The roadmap gate, unchanged:

> `.nsys-rep` trace of the complete pipeline; GPU idle gaps caused by image
> decoding, dynamic tiling and host-to-device transfer identified and
> documented.

This spec states what "the complete pipeline", "idle gap" and "caused by"
mean here, so the audit is checkable before any trace exists. The audit
measures. It changes no code path that serves requests.

## What P1.3 leaves open

From the P1.3 `dev` runs (decision log 2026-11-29, correction):

- At C = 1, latency fits `fixed + per-token × output tokens` with
  R² ≥ 0.95. For the frozen E2 (2B W4A16, vLLM 0.33.0) the fixed part is
  1.02 s and the per-token cost 3.8 ms; answers are ≈ 495 tokens.
- At C = 32, E2 levels off at 0.853 docs/s, close to 1 / 1.0 s.
- Hypothesis: a per-sheet stage that does not overlap across requests caps
  throughput. Its candidates are the client, image decode, the image
  processor ("dynamic tiling": Qwen's dynamic-resolution resize and patch
  layout), the transfer to the GPU, the vision encoder and prefill.

P2.1 confirms or refutes this with measured stage times. Either outcome
passes the gate if it is measured and documented as defined below.

## The pipeline and its stages

One request of the frozen E2 configuration, as served in P1.3
(`scripts/p1_3_serve.sh`, `drawing-serve-bench`). Input: one 2560 px
grayscale PNG (≈ 2560 × 1810, ≈ 2 MiB), the extract-v3 prompt, greedy
decoding.

| Stage | Where | What |
|---|---|---|
| S0 client | benchmark process, CPU | base64, JSON, HTTP send (the resize to 2560 px happens before the timed loop, as in P1.3) |
| S1 decode | vLLM API server, CPU | base64 and PNG decode to an image |
| S2 tiling | vLLM API server, CPU | `Qwen2VLImageProcessorFast` (`Qwen3VLProcessor`): resize to multiples of 32 px, normalization, patch layout into `pixel_values` (≈ 4.5k image tokens, ≈ 18k patches) |
| S3 transfer | API server → engine core → GPU | inter-process hand-off of `pixel_values`, then host-to-device copy |
| S4 vision | GPU | vision encoder (eager; vLLM does not compile or graph it here) |
| S5 prefill | GPU | ≈ 5.5k prompt tokens, chunked |
| S6 decode | GPU | ≈ 495 steps, CUDA graphs |
| S7 return | CPU | detokenize, HTTP response |

The stage list and the processor class are checked against the trace and
the code in the probe (below). A difference is logged and corrected here
before the measured runs.

## Configurations (Q1)

**Proposed:**

- **A. E2 at C = 1**: the cleanest per-stage timeline; no overlap between
  requests.
- **B. E2 at C = 32**: the load at which throughput levels off; shows
  which stage serializes.
- **C. E0 at C = 1** (secondary): PyTorch BF16 runs the same image
  processor inside its own process, so its stages are easy to mark with
  NVTX. This is the reference path for `P2.2`.

Everything else as frozen in P1.3: same checkpoints, prompt, 2560 px,
decoding, KV budget, prefix caching off. vLLM's multimodal processor cache
stays at its default; P1.3 saw a 0.0 % hit rate in every run. The audit
records the hit rate again, and any hit is reported.

## Method

### 1. Probe (short, before the measured runs)

Establish and log, on 10 `dev` sheets:

- how nsys captures all three processes (client, API server, engine core):
  `--trace-fork-before-exec=true`, `--cuda-graph-trace=node`, and a
  capture window. Either vLLM's `--profiler-config '{"profiler": "cuda"}'`
  with its start/stop profile endpoints and nsys `--capture-range=cudaProfilerApi`,
  or a fixed `--delay`/`--duration` window. Which one covers the CPU stages
  of the API server is checked, not assumed.
- how CPU stages are marked without editing vLLM: nsys Python function
  tracing (`--python-functions-trace` with a JSON list of the processor and
  decode functions) or CPU sampling with Python backtraces. Our own code
  (client, E0 harness) uses NVTX ranges.
- the overhead: E2 throughput at C = 1 and 32 with and without nsys on the
  same requests. Overhead above 10 % is reported, and stage times are then
  read only from the offline stage benchmark (step 3).

### 2. Traces

Per configuration, a run with rule-1 counts (20 warmup + 200 timed at
C = 1, 64 + 320 at C = 32), capturing a steady-state window of at least
30 timed requests. The traced window is the timed phase only.

Recorded per trace: `.nsys-rep`, its SQLite export (`nsys export`), the
`nsys stats` reports used, the exact command, nsys version, driver, CUDA,
library versions, git commit and `"platform": "rtx3090_server"`.

### 3. Offline stage benchmark (CPU stages)

The CPU stages S1–S3 are also timed outside the server, on the same 200
`dev` sheets, by a new tool (`drawing-prep-bench`). It calls the same
library functions vLLM calls, with the same arguments, and ends with the
host-to-device copy followed by `torch.cuda.synchronize()`. 20 warmup and
≥ 200 timed sheets; p50 / p95 / p99 per stage. It also times batches of 8
and 32 sheets, so the `P2.2` baseline exists (Q3).

### 4. Analysis (`scripts/p2_1_analyze.py`)

Reads the SQLite exports and writes the tables below. It is unit-tested on
a small hand-built SQLite file with known gaps.

## Definitions

- **GPU busy:** at least one kernel or memory copy running on the GPU
  (the union of their intervals, from the trace).
- **Idle gap:** a maximal interval inside the traced window with nothing
  running on the GPU, of at least **1 ms** (shorter gaps are counted in
  total but not attributed one by one).
- **Attribution:** an idle gap is attributed to the CPU stage(s) active
  in the API server or engine core during it (Python function ranges or
  NVTX), or to "scheduler / framework" (engine-core activity outside the
  stages), or to "waiting for requests" (no request in flight). A gap
  with no matching activity is "unattributed".
- **Stage time per sheet:** for GPU stages, the summed kernel time of that
  stage's kernels per request; for CPU stages, the duration of the
  stage's range. Reported as p50 / p95 / p99.

## The gate, made checkable

P2.1 passes when all of these hold, on `dev`:

1. **Traces exist** for configurations A–C (or as amended by Q1), with the
   provenance above.
2. **GPU busy fraction** of each traced window is reported.
3. **Attribution covers the idle time:** at least 90 % of the idle time
   in gaps of ≥ 1 ms is attributed to a named cause; the rest is reported
   as unattributed.
4. **The roadmap's three causes get a number each:** image decoding (S1),
   dynamic tiling (S2) and host-to-device transfer (S3). Each has time
   per sheet (p50 / p95 / p99) and its share of idle time at C = 1 and
   C = 32. "Not a bottleneck" is a valid result if the numbers show it.
5. **Closure:** at C = 1, the stage times S0–S7 add up to the measured
   end-to-end latency within 10 %, and S0–S5 add up to the P1.3 fixed
   part (1.02 s) within 15 %.
6. **The P1.3 hypothesis is decided:** the stage (or stages) that limit
   C = 32 throughput are named with their numbers, or the hypothesis is
   refuted.
7. **The `P2.2` baseline is fixed:** the "image batch preparation time"
   (Q3) measured with rule-1 counts and written to the decision log.

## The `P2.2` baseline (Q3)

`P2.2` asks for a 3–5× reduction in "image batch preparation time". That
number needs a fixed denominator before any kernel exists.

**Proposed:** image batch preparation = S1 + S2 + S3 for a batch of
**8** sheets at 2560 px (PNG bytes in, `pixel_values` on the GPU,
synchronized), measured by `drawing-prep-bench` with the library versions
frozen in P1.3. The batch of 32 is reported beside it.

Two facts for `P2.2`, recorded here so they are not discovered late:

- The benchmark sheets are **PNG**. nvJPEG decodes JPEG only, and
  `torchvision.io.decode_png` runs on the CPU. GPU PNG decode needs
  another library (for example nvImageCodec), or the `P2.2` kernel starts
  from decoded pixels. Which one is a `P2.2` spec question.
- The processor in use is already a "fast" torch-based processor
  (`Qwen2VLImageProcessorFast`). The `P2.2` reference is this path, as
  served.

## Outputs (Q2)

- `artifacts/p2.1/<config>/`: `stats/` (CSV from `nsys stats`), `gaps.json`,
  `stages.json`, `run.json` (provenance, overhead check), `summary.md`.
- `artifacts/p2.1/prep-bench/`: offline stage times.
- `.nsys-rep` and SQLite files: **proposed** to stay in
  `build/p2.1/traces/` (a link to `/data`, which has the free disk; the
  system disk has 26 GB free) with their SHA-256 in `run.json`, and to be
  attached to the GitHub release at `P1.4`. A C = 1 trace is probably
  100 MB or more, too large for git.

## Failure behaviour

- nsys cannot capture a process (for example the API server) → the probe
  says so; stage times for that process come from step 3 only, and the
  gate's criterion 3 is judged on the processes that were captured.
  Logged as a deviation.
- Overhead above 10 % → reported; stage times from step 3 (see Method 1).
- A traced run's answers differ from P1.3's for the same sheet → reported
  (the audit must not change behaviour); the run is kept but flagged.
- Disk: traces are checked for size after the probe; free disk is checked
  before each run.

## Acceptance

- [x] Spec accepted by the owner (Q1–Q3).
- [ ] `drawing-prep-bench` and `scripts/p2_1_analyze.py` tested without a
      GPU (synthetic SQLite with known gaps, fake processor); rule-1
      counts enforced; `test` refused.
- [ ] Probe done and logged: capture mode, stage marking, overhead.
- [ ] Traces and analysis for the configurations; the seven gate points
      above, reported met or not.
- [ ] `docs/journey.md` chapter; Milestone Report.
- [ ] `ruff`, `mypy --strict`, `pytest` pass.

## Risks

- **nsys and vLLM's multi-process layout:** the API server may not be
  captured by the CUDA-profiler capture range. Mitigation: the probe, and
  the offline stage benchmark as an independent check.
- **CUDA-graph decode hides kernel names** without `--cuda-graph-trace=node`,
  which adds overhead. Measured in the probe.
- **Trace size:** a C = 32 window may be several GB. The window is kept
  short.

## Out of scope

- Any change to serving (no fixes, no kernel); that is `P2.2` and later.
- `test` split.
- Nsight Compute (that is `P2.2`'s memory-traffic criterion).
- The 4B.

## Owner decisions

- **Q1 configurations:** A + B + C as above? (Recommended.)
- **Q2 trace storage:** `.nsys-rep` in `build/` with hashes, attached to
  the release at `P1.4`? (Recommended.) Alternatives: Git LFS, or commit
  only a small C = 1 trace.
- **Q3 `P2.2` baseline:** S1 + S2 + S3 for 8 sheets at 2560 px, as served?
  (Recommended.)

## Decision log

- 2026-11-29 decision: P2.1 starts as a spec while `P1.0` owner tasks are
  open (owner, in session). It uses `dev` only.
- 2026-11-29 decision (owner): spec accepted; Q1 configurations A + B + C;
  Q2 traces on `/data` with SHA-256, attached to the release at `P1.4`;
  Q3 `P2.2` baseline = S1 + S2 + S3 for 8 sheets at 2560 px, as served.
