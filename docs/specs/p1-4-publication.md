# Spec P1.4 — publication

Status: accepted (owner, 2026-12-08). Gate `P1.4` in [`../roadmap.md`](../roadmap.md).

## Problem

Gates `P1.0`–`P1.3`, `P2.1` and `P2.2` are measured. Before the repository
can be made public, a reader needs three things: a README that tells the story
honestly (including the misses and the gap between generated and real
drawings), a reproducible answer to "what does one sheet cost on this card
compared with an API", and evidence that nothing in the tree or the history
should not be published.

This gate changes no gate, metric, schema, lock or published number, scores
nothing on `test`, and re-runs no `P1.3`/`P2.2b` configuration on `test`.

## Parts

### 1. Public story

- `README.md`: status, results table, the practical takeaway (below), how to
  reproduce, licence and attribution. Every number in it comes from a
  committed artifact; `tests/test_readme_numbers.py` checks them against
  `artifacts/test/summary.json`, `artifacts/p1.3/summary-2b.md`'s run files
  and `artifacts/p1.4/unit-economics.json`.
- Practical takeaway (owner, 2026-12-08, spec P1.2r):
  - in-domain drawings (a fixed CAD template): the fine-tuned 2B student,
    served as vLLM W4A16, optionally with the INT8 vision-attention plugin;
  - real drawings from unknown layouts, without in-domain training data: the
    raw 9B is the strongest local model measured (0.511 critical F1 on the 60
    real `test` sheets, above the 27B teacher's 0.484); fine-tuning on
    generated sheets alone does not carry over to them.
- Licence: Apache-2.0 for code, docs and model cards (owner, 2026-12-08).
  Third-party material keeps its own terms: [`../../NOTICE.md`](../../NOTICE.md).

### 2. Unit economics

One command, `uv run python scripts/p1_4_unit_economics.py`, writes
`artifacts/p1.4/unit-economics.{json,md}`: the cost of 100,000 sheets on one
RTX 3090 against frontier vision APIs at list prices.

- **Local throughput:** `documents_per_second` of the committed `dev` runs at
  C = 32: E2 (`artifacts/p1.3/e2-vllm-w4a16/2b/c32/run.json`) and E2 + INT8
  vision attention (`artifacts/p2.2/kernel/int8-c32/run.json`).
- **Board power:** not recorded before, so measured on `dev` only by
  `scripts/p1_4_power.sh e2|e2-int8 OUT`: the same server and client as the
  committed runs, C = 32, all 200 `dev` sheets, `nvidia-smi power.draw` every
  200 ms; 30 s of loaded-idle before the benchmark. The calculator uses the
  median over the benchmark window (steady load); mean and p95 are reported. The replay's
  throughput and `dev` accuracy are recorded next to it as a sanity check, not
  used.
- **Local cost** = electricity + GPU write-off (formulas in
  `src/drawing_extraction/economics.py`). The rest of the machine (100 W) and
  power-supply efficiency (0.9) are stated assumptions, not measurements.
  Electricity default: U.S. EIA average commercial price, September 2026
  (owner decision: a cited public average, overridable with `--usd-per-kwh`).
  GPU price: NVIDIA launch price; life 3 years, busy 50 % (assumptions).
- **API cost** per sheet = (image tokens + prompt tokens) × input price +
  output tokens × output price, standard and batch. Image tokens follow each
  provider's published rule for the 2560 × 1810 px sheet; prompt tokens are the
  `extract-v3` prompt in the student's tokenizer; output tokens are the
  student's mean on `dev`. No API was called; their accuracy is unknown and the
  report says so.
- Inputs live in `docs/p1.4/unit-economics-inputs.json`, each with source,
  check date and a `verified` flag (false where the source did not state the
  value verbatim or the value is an assumption).
- Test: `tests/test_economics.py` checks the arithmetic by hand on fixed inputs
  (CPU only).

### 3. Model cards

`docs/model-cards/` holds cards for the two weights the owner chose to prepare
(2026-12-08): the frozen merged 2B in BF16 and its W4A16 form. They state base
model and licence, training data (generated sheets only), metrics from
`artifacts/test/summary.json`, the real-drawing weakness, intended use and
hardware. Nothing is uploaded in this gate.

### 4. Release audit

To the standard of the program's earlier releases:

- privacy scan of the tree and the whole history with the program's private
  term list (kept outside this repository; only the outcome is reported here);
- licence and provenance table of everything that is redistributed or used
  (code dependencies at the top level, fonts, the human slice, base models,
  teacher, evaluation-only labels, dataset lists) in `NOTICE.md`;
- every claim about an upstream project carries a dated upstream-status block;
- clean clone outside the workspace: `uv sync --dev`, ruff, mypy, pytest pass
  and the generated summaries (`scripts/test_summary.py`,
  `scripts/p1_4_unit_economics.py`) regenerate byte-identical.

## Stop rule

No `git push`, no visibility change and no upload of weights or cards until
the owner approves the P1.4 release report.

## Acceptance

- [x] README rewritten; README-number test passes
- [x] `LICENSE` (Apache-2.0) and `NOTICE.md`
- [x] board power measured for E2 and E2 + INT8 on `dev`; calculator artifact
      generated; arithmetic test passes
- [x] two model cards committed
- [x] audit: privacy scan clean or every hit explained; upstream blocks;
      clean-clone check passes ([`../p1.4/release-audit.md`](../p1.4/release-audit.md))
- [x] release report written; owner approved the GitHub release (2026-12-08); Hugging Face upload on hold

## Decision log

- 2026-12-08 decision: board power is sampled with `nvidia-smi power.draw` at 200 ms over the benchmark window of a `dev` replay at C = 32; throughput for the cost comes from the committed runs, not the replay, so the published numbers stay the P1.3/P2.2 ones (why: no power was recorded before; `test` is not re-run).
- 2026-12-08 decision: frontier models: per provider the cheapest model with documented image input and the flagship (Anthropic Haiku 5.5 / Fable 5.2, OpenAI gpt-5.6-luna / gpt-6.2-astra, Google Gemini 3.1 Flash-Lite / Gemini 4 Hydrogen, because Gemini 4 Carbon's image input could not be verified); prices read from the providers' pages on 2026-12-08 (why: brief lets the agent choose with sources).
- 2026-12-08 decision: electricity default is the EIA U.S. commercial average (14.27 ¢/kWh, September 2026) rather than residential, since a sheet-processing service is a business use (why: owner asked for a cited public average; residential 18.17 ¢ is listed as the alternative).
- 2026-12-08 deviation: the calculator uses the median board power, not the mean. E2 replay: mean 369 W, median 415 W, p95 417 W, 81 % of samples above 400 W; the window includes the client's start-up, warm-up and the tail of the last requests, which a 100,000-sheet run hardly has. The replay reproduced the committed run (0.853 sheets/s, `dev` critical F1 0.9880). (why: the mean would understate steady-state energy by about 11 %)
- 2026-12-08 decision: home paths in vLLM server logs (`/home/<user>/.cache/vllm/…`, torch-compile cache) are replaced by `~/` in the P1.4 logs before committing and, in a separate commit, in the 22 logs already committed by P1.3/P2.x; nothing else in those files changes. The paths stay in git history; whether to rewrite it is the owner's decision (why: the brief lets the agent fix path leaks in its own files in new commits, not rewrite history)
- 2026-12-08 result: audit done at `0588e17` (`docs/p1.4/release-audit.md`): privacy hits only false positives at HEAD; home path in 7 older commits' logs (history kept, owner decision); clean clone passes and regenerates both summaries byte-identical.
- 2026-12-08 decision (owner): git history stays as it is (home path in 7 older logs, two forms of the no-reply address); the release audit describes the privacy-scan false positives generically; push to GitHub and make the repository public approved; Hugging Face upload on hold until the owner names the target repositories.
- 2026-12-08 decision (owner): weights uploaded public to Hugging Face as `Pawora/drawing-extraction-qwen3.5-2b` (BF16) and `Pawora/drawing-extraction-qwen3.5-2b-w4a16`, each with its card from `docs/model-cards/` as README (links made absolute for Hugging Face); files checked against the hashes in `checkpoint.json`.
