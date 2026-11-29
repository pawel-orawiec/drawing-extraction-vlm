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
- vLLM's processor is already the "fast" torch-based one
  (`Qwen2VLImageProcessorFast`); E0's transformers 5.5.0 loads the slow
  one (decision log). The `P2.2` reference is vLLM's path, as served.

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
- [x] `drawing-prep-bench` and `scripts/p2_1_analyze.py` tested without a
      GPU (synthetic SQLite with known gaps, fake processor); rule-1
      counts enforced; `test` refused.
- [x] Probe done and logged: capture mode, stage marking, overhead.
- [x] Traces and analysis for the configurations; the seven gate points
      above, reported met or not (Results).
- [x] `docs/journey.md` chapter; Milestone Report (HQ `docs/briefing/p2-1-audit/report.md`).
- [x] `ruff`, `mypy --strict`, `pytest` pass.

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

## Results (`dev`, 2B, `rtx3090_server`)

Traced runs `artifacts/p2.1/{a,b,c}/run/` (commit a180d70, clean),
analysis `artifacts/p2.1/{a,b,c}/audit/` (commit 4d9c01a, clean), offline
timing `artifacts/p2.1/prep-bench/`. Trace files on `/data` with their
SHA-256 in `artifacts/p2.1/trace-sha256.txt`.

| Gate point | A: E2, C = 1 | B: E2, C = 32 | C: E0, C = 1 | Met |
|---|---|---|---|---|
| 1. Traces with provenance | 39 timed requests, overhead +1.0 % | 65 requests (33 complete), +0.5 % | 29 requests, overhead **+32 %** (flagged) | yes |
| 2. GPU busy | 96.1 % of 117.2 s | 99.7 % of 68.0 s | 28.4 % of 499.8 s | yes |
| 3. Idle in gaps ≥ 1 ms attributed | 97.1 % of 3.64 s | 100 % of 0.020 s | 99.7 % of 6.47 s | yes |
| 4. S1 / S2 / S3 per sheet, p50 / p95 / p99 | below | below | from offline timing | yes |
| 5. Closure | S0-S7 / latency 0.988 (min 0.987); S0-S5 1.002 s = 0.982 of 1.02 s | n/a | kernel definition 0.297 (launch-bound); wall variant 0.949; S0-S5 1.209 s = 0.991 of 1.22 s | yes (on A) |
| 6. P1.3 hypothesis | | decided: below | | yes |
| 7. `P2.2` baseline | 621.9 ms p50 for 8 sheets (S1 + S2 + S3, vLLM path) | | | yes |

**Gate point 4, the roadmap's three causes** (ms per sheet, p50 / p95 / p99;
share = their idle-gap seconds ÷ all idle time in gaps ≥ 1 ms):

| Cause | A trace (C = 1) | share of idle, C = 1 | B trace (C = 32) | share of idle, C = 32 | offline, vLLM B = 1 |
|---|---|---|---|---|---|
| S1 image decode | 39 / 44 / 45 | 31 % (1.13 s of 3.64 s) | 39 / 50 / 62 | 0 % | 17.8 / 39.9 / 41.2 |
| S2 dynamic tiling | 36 / 39 / 40 | 39 % (1.43 s) | 38 / 46 / 76 | ≈ 0 (0.020 s, overlapping framework) | 46.2 / 49.2 / 53.2 |
| S3 transfer (hand-off + copy) | 14 / 16 / 16 | 15 % (0.53 s) | not staged | 0 % | IPC encode 0.2, H2D 4.1 |

S1 is two groups, not one spread: the 100 clean `dev` sheets decode in
≈ 18 ms, the 100 scan-damaged ones (levels 1-3) in ≈ 40 ms (larger PNGs);
the `dev` order alternates them, which is the probe's "every second
request is slower". Idle time is small at C = 1 (3.9 % of the window) and
nil at C = 32, so these three causes cost at most ≈ 3 % of C = 1 latency
and nothing measurable at C = 32. "Not a bottleneck" is the result. The
trace's S3 (14 ms) includes the ZMQ socket transfer of `pixel_values`
between the API server and the engine core; the offline IPC number times
the encode only.

**Gate point 6, the hypothesis.** *Confirmed for the GPU, refuted for the
CPU stages.* At C = 32 the GPU is busy 99.7 % of the window; the CPU
stages leave 0.020 s of gaps in 68 s. The GPU does 67.9 s of work for 64
vision passes, ≈ 1.06 s per sheet, which caps throughput near 0.94
sheets/s. The client log agrees: completions 32-288 of the timed phase
run at 0.954 sheets/s (P1.3's untraced run: 0.967); the run's 0.849 docs/s
is over a window from the first timed send to the last answer, which
holds about one request latency at each end with few completions. Of that
GPU time the vision encoder is 40.2 s (**59 %**, 0.628 s per sheet, the
same as at C = 1: one image per encoder call, eager, not batched across
requests); prefill and decode share the other 41 %. At C = 1 the
per-sheet GPU work is S4 0.627 s and S5 0.274 s (prefill in 3 chunks of
≤ 2048 tokens), together 90 % of the 1.00 s fixed part. The stage that
limits C = 32 throughput is the vision encoder (S4), then prefill (S5).

**For `P2.2`:** its target, image batch preparation (S1 + S2 + S3), is
CPU work that already overlaps GPU work at C = 32. A 3-5× faster
preparation would shorten C = 1 latency by ≈ 60-70 ms of 2.87 s and
would not raise C = 32 throughput. The gate as written stays measurable
(baseline above); whether it is still the right target is an owner
question (Milestone Report).

## Decision log

- 2026-11-29 decision: P2.1 starts as a spec while `P1.0` owner tasks are
  open (owner, in session). It uses `dev` only.
- 2026-11-29 decision (owner): spec accepted; Q1 configurations A + B + C;
  Q2 traces on `/data` with SHA-256, attached to the release at `P1.4`;
  Q3 `P2.2` baseline = S1 + S2 + S3 for 8 sheets at 2560 px, as served.
- 2026-11-29 finding: vLLM 0.33.0 runs the image processor inside
  `set_default_torch_num_threads()`, which sets torch to `OMP_NUM_THREADS`
  threads, or **1** when it is unset. `scripts/p1_3_serve.sh` does not
  set it, so every P1.3 vLLM run tiled images with one torch thread
  (E0 used the default, 8). This is a candidate cause for the ≈ 1 s fixed
  cost, to be measured, not assumed. The audit keeps the served setting.
- 2026-11-29 finding: the API server's multimodal cache is vLLM's
  key-replicated LRU sender cache (4 GiB). A repeated image comes back as
  an empty item and is not processed again. P1.3 had a 0.0 % hit rate (each
  2560 px sheet's `pixel_values` is large, so the 200-sheet cycle evicts).
  The offline benchmark counts hits per iteration, and its summary reports
  them.
- 2026-11-29 decision: the offline stage benchmark (`drawing-prep-bench`,
  `src/drawing_extraction/engine/prep_bench.py`, backends in
  `prep_backends.py`, wrapper `scripts/p2_1_prep_bench.sh`) runs vLLM's
  own code for S1–S3 (`ImageMediaIO.load_base64`, the renderer's
  `_process_multimodal` with the served cache and thread settings, msgpack
  encode/decode of the item, `group_and_batch_mm_kwargs` to the GPU with
  vLLM's pin-memory setting). S2 includes the per-request chat-template
  tokenization (≈ 1k text tokens). Not covered offline: HTTP transport, the
  server's JSON parse and the ZMQ socket copy; the trace covers those.
  Each sheet's prompt must expand to the 5552 tokens P1.3 served, or the
  run stops.
- 2026-11-29 decision: the trace analysis (`src/drawing_extraction/engine/nsys_audit.py`,
  `scripts/p2_1_analyze.py`) takes range names from a config
  (`scripts/p2_1_audit.json`) and the Python functions to trace from
  `scripts/p2_1_functions.json`. Both are first guesses that the probe
  confirms or corrects. The closure sums only non-nesting stages
  (`closure_stages`).
- 2026-11-29 finding (smoke run, `build/p2.1/smoke/`, not an artifact; the
  measured run follows the Plan Brief): with rule-1 counts (20 + 200, B = 1),
  vLLM's S1–S3 take 86 ms per sheet at p50 (decode 16, tiling 46, msgpack
  0.2, host-to-device 4 ms; client body 0.4 ms), and E0's take 170 ms
  (decode 17, tiling 117, copy 17 ms). Every sheet expanded to the 5552
  tokens that were served; there were no cache hits. If the trace agrees,
  image preparation is about 9 % of the ≈ 1.0 s fixed cost per sheet, and
  the rest is on the GPU (vision encoder, prefill). This bears on `P2.2`:
  a 3–5× faster preparation would save ≈ 60–70 ms per sheet.
- 2026-11-29 finding: E0 (transformers 5.5.0) loads the **slow**
  `Qwen2VLImageProcessor`. vLLM (transformers 5.20.2) uses
  `Qwen2VLImageProcessorFast`. The `P2.2` reference path ("as served") is
  vLLM's; the spec text about the fast processor holds for vLLM only.
- 2026-11-29 result (phase 2, `artifacts/p2.1/prep-bench/`, rule-1 counts,
  `rtx3090_server`): vLLM S1 + S2 + S3 at p50 / p95 / p99: B = 1 86.4 /
  92.2 / 95.7 ms; B = 8 621.9 / 639.5 / 652.7 ms; B = 32 2459 / 2509 /
  2518 ms. E0 at B = 1: 171.3 / 194.8 / 197.2 ms. No cache hits; every
  sheet expanded to 5552 tokens. Per sheet, decode and tiling cost more in
  batches (B = 8: decode 27, tiling 46 ms per sheet; B = 1: 18 and 46).
- 2026-11-29 decision: **`P2.2` baseline** (spec Q3): image batch
  preparation for 8 sheets at 2560 px, as served by vLLM 0.33.0 (S1 + S2 +
  S3), is **621.9 ms at p50** (p95 639.5, p99 652.7;
  `artifacts/p2.1/prep-bench/vllm-b8`, commit 0ed3a82).
- 2026-11-29 deviation: the first B = 8 run had a dirty tree (trace tooling
  being edited, not the timed code path). It was moved to
  `build/p2.1/invalid/` and rerun clean; the two agree within 1 %.
- 2026-11-29 result (probe, phase 1; traces in `build/p2.1/traces/probe-*`,
  not artifacts): one `nsys launch` session with `--trace-fork-before-exec`
  captures all three processes: client, vLLM API server and engine core
  (all kernels in the engine core). The trace window is opened and closed
  by the client with `nsys start/stop` after N timed requests (`TraceWindow`
  in `serve_bench.py`). Size: ≈ 29 MB per request at C = 1 for E2
  (`.nsys-rep` + SQLite, with `--cuda-graph-trace=node`), ≈ 110 MB for E0.
  Tracing overhead in the probe: E2 latency p50 2.98 s, at the P1.3 fit for
  these answers; E0 ≈ 13 % slower than the P1.3 fit (to be measured in run C).
- 2026-11-29 correction (probe): vLLM 0.33.0 serves with the **V2 model
  runner** (`vllm.v1.worker.gpu.model_runner`, log "Using V2 Model Runner")
  and async scheduling (`EngineCore.step_with_batch_queue`), so the first
  function list traced nothing in the engine. Corrected in
  `scripts/p2_1_functions.json`: `EngineCore.step_with_batch_queue`,
  `GPUModelRunner.execute_model / sample_tokens / prepare_inputs`,
  `EncoderRunner.execute_mm_encoder / prepare_mm_inputs`; added
  `MediaConnector._load_data_url`, `safe_apply_chat_template`,
  `InputProcessor.process_inputs` and `json.loads` after the second probe
  left 20 % of the gap time uncovered.
- 2026-11-29 decision (probe): two hand-offs run no Python function and
  are named as **derived intervals** (`nsys_audit.derived`): S0 includes the
  HTTP body arriving (client send start → server `json.loads`), and S3
  includes the inter-process hand-off of `pixel_values` (API server msgpack
  encode end → engine core `preprocess_add_request`, ≈ 11.5 ms: the ZMQ
  copy). With them the probe attributes 97 % of the ≥ 1 ms gap time.
- 2026-11-29 decision (probe): the closure follows the Definitions: CPU
  stages S0-S3 as range time, GPU stages as kernel time. S4 = kernels
  launched in `execute_mm_encoder`; S5 = kernels of each request's first
  3 model steps minus S4 (vLLM's API-server default chunk on a 24 GB GPU
  is 2048 tokens, so 5552 prompt tokens prefill in 3 steps; the probe's
  steps: ≈ 711, 98, 74 ms, then ≤ 4.7 ms per decode step); S6 = the
  remaining steps; S7 = from the last kernel to the response. S7 comes out
  ≈ 0 because async scheduling runs one step past the last token, which
  overlaps the return. Probe (10 requests, not a measurement): stage sum /
  latency 0.988; S0-S5 0.964 s against the 1.02 s reference.
- 2026-11-29 finding (probe, to be confirmed by the runs): at C = 1 the
  E2 GPU is busy ≈ 96 % of the window. Per request, the vision encoder
  takes ≈ 621 ms of kernel time and the prefill ≈ 272 ms; image decode +
  tiling ≈ 52-75 ms. The fixed ≈ 1 s is mostly GPU work, not CPU image
  preparation.
- 2026-11-29 decision: gate point 5 (closure) is judged on configuration
  A: its reference, the 1.02 s fixed part, is E2's. In E0 (configuration C)
  decode is launch-bound (probe: `forward` 25 ms wall, 8 ms of kernels; GPU
  busy 33 %), so kernel time cannot add up to latency; C is reported with
  the spec definition and, beside it, a wall-time variant
  (`scripts/p2_1_audit_torch_wall.json`), informative only. The owner can
  overrule this reading.
- 2026-11-29 decision: trace windows: A 40 timed requests after 10; B 96
  after 64; C 30 after 10 (E0 ≈ 80 MB of SQLite per request; the brief
  allows ≥ 30).
- 2026-11-29 result (phase 3): the three traced runs ran at a180d70 with a
  clean tree (`git_dirty: false`), every nsys start/stop command returned
  0. Against P1.3 (`scripts/p2_1_compare.py`, `artifacts/p2.1/<cfg>/run/compare.json`):
  A (E2, C = 1) 0.3456 vs 0.3445 docs/s, in-window latency per sheet
  +1.0 % (39 requests), 200/200 answers byte-equal; B (E2, C = 32) 0.8491
  vs 0.8531 docs/s, in-window +0.2 % (64 requests), 199/200 byte-equal;
  C (E0, C = 1) 0.0662 vs 0.0780 docs/s, in-window **+32 %** (29 requests),
  200/200 byte-equal.
- 2026-11-29 deviation (Failure behaviour, overhead): C's tracing overhead
  is 32 %, above the 10 % limit (the probe's 3 requests suggested ≈ 13 %;
  Python function tracing of the launch-bound E0 decode loop costs more
  than in vLLM, whose decode runs as CUDA graphs). As the spec says, E0's
  CPU stage times are taken from the offline timing
  (`artifacts/p2.1/prep-bench/torch-b1`), and C's trace is used for the
  GPU busy fraction, the gaps and the GPU kernel times only. Wall times
  in C's trace are inflated and are not used as stage times.
- 2026-11-29 finding (phase 3): B's one differing answer
  (`iso_a3_v1-0100042-d1`) has the same items in another order (a chamfer
  entry moved); batched decoding at C = 32 is not bit-reproducible (P1.3
  spec, non-determinism). Flagged, kept; the audit did not change
  behaviour.
- 2026-11-29 deviation (Outputs): trace checksums are written to
  `artifacts/p2.1/trace-sha256.txt` (both `.nsys-rep` and SQLite per run)
  and the SQLite hash also to each `audit.json`, not into `run.json`,
  which is the harness's own evidence and is not edited by hand. Gaps
  and stage times are in `audit.json` / `audit.md` (as the brief names
  them) rather than separate `gaps.json` / `stages.json`.
- 2026-11-29 correction (analysis): `nsys stop` closes the ranges still
  open, so the last request of each trace was counted as a request of
  0.1 s (A) or without its vision step (C). The analysis now leaves out
  any range that ends within 1 ms of the trace's last range end
  (`requests_truncated` in `audit.json`) from the stage tables, the
  closure and the request count; they still bound the window and count
  as in flight and as gap causes, because they were running (a first
  version also dropped them from the window, which cut B's window from
  68 s to 35 s; corrected before any number was kept). `audit.json` now also records the analysis commit, its
  command and the traced run's platform (`--run`). The first analysis
  outputs were moved to `build/p2.1/invalid/audit-first-pass/` and the
  analysis rerun.
- 2026-11-29 finding: the bimodal S1 decode time is the sheet's scan
  damage: all 100 clean `dev` sheets ≈ 18 ms, all 100 damaged ones
  ≈ 40 ms (offline, per sheet); `dev` alternates them.
- 2026-11-29 result (phase 4): all seven gate points met on `dev` (Results).
  Gate point 5 judged on A (decision above); C's kernel-time closure is
  0.297 by construction of the launch-bound E0 decode, its wall variant
  0.949. Hypothesis: C = 32 throughput is capped by GPU work per sheet,
  59 % of it the vision encoder (0.628 s per sheet); the CPU stages
  S0-S3 are not a bottleneck (0.020 s of gaps in 68 s at C = 32).
- 2026-11-29 question (owner, P2.2): the `P2.2` target (S1 + S2 + S3) is
  ≈ 3 % of C = 1 latency and invisible in C = 32 throughput. Keep `P2.2`
  as written, or re-aim it (for example at the vision encoder)? A spec
  change for `P2.2` is the owner's decision; nothing is changed here.
- 2026-11-29 decision (owner, answers the P2.2 question above): do both.
  `P2.2` keeps the image-preparation kernel as written (first part) and
  adds a second part aimed at the vision encoder. The roadmap change is
  made through the `P2.2` spec, which the owner accepts before any kernel
  work.
