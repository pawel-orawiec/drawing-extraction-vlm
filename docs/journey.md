# The story so far — from a benchmark to a 2B student and its trace

A plain-language account of how the project got where it is: what was
built, what was measured, what went wrong, and what each decision rested
on. Every number links back to a decision-log line in a spec and to a
committed artifact; nothing here is a new claim. Status on 2026-11-29:
`P1.0`–`P1.3` built and measured on `dev`, the `P2.1` trace audit done, and
the `P2.2b` 8-bit vision attention served and scored on `dev`, and the
`P2.2a` image-preparation kernel measured on `dev`.
Since 2026-12-05 the `test` split is open: the teacher, the raw 2B, the
frozen student, the raw and fine-tuned 4B, the raw 9B, P1.3's engines and P2.2b's
8-bit attention are scored on it (see "The first `test` scores").
Since 2026-12-08 the real-drawing follow-up (P1.2r) is closed and `P1.4`,
the publication, is in its release audit: cost per 100,000 sheets, model
cards, licences and a privacy and clean-clone check (see "P1.4: what a
sheet costs").

The research question: **can a small open model, fine-tuned on one RTX 3090,
read engineering drawings (dimensions, tolerances, fits, title block, parts
list) as well as a large model, and much faster?**

## The pipeline

1. **A benchmark before any model** (`P1.0`). A synthetic drawing generator
   produces sheets whose correct answer is known by construction, plus scan
   damage at four levels. A separate check reads the text back out of the
   PDF and proves the printed values match the answer key, so the labels do
   not depend on the code that scores them. Frozen as `p1.0-synthetic-v1`:
   `dev` 200 sheets of the training layout; `test` 480 sheets, half of them
   on two layouts no model ever trains on (ISO-style and ASME/inch).
2. **Baselines** (`P1.1`). A large teacher (Qwen3.8 27B, quantized, via
   ollama) against raw Qwen3.5 students in plain PyTorch BF16, swept over
   five image resolutions.
3. **Fine-tuning** (`P1.2`). 16-bit LoRA on 1 000 synthetic drawings (2 000
   sheets) of the training layout. Labels come from the generator, not the
   teacher: the truth is known, so there is nothing to distil.
4. **A harder yardstick.** `dev` saturated, so a third, never-trained layout
   (`p1.2-select-v1`, 200 sheets, monospaced CAD lettering, different title
   block and parts list) was built only for choosing between runs, keeping
   `test` untouched.
5. **Smaller students, speed, data size, merging** — measured on that
   yardstick and with the rule-1 timing method (20 warmup + 200 timed
   requests, synchronized, p50/p95/p99).

## What actually happened

Critical-field F1, 2560 px long side. `dev` = seen layout, *unseen* = the
selection layout. Times are p50 seconds per sheet, batch 1, RTX 3090.

| Stage | `dev` | Unseen layout | Valid JSON (unseen) | Seconds / sheet |
|---|---:|---:|---:|---:|
| Teacher, Qwen3.8 27B (quantized, 3307 px) | 0.964 | — | — | — |
| Raw 9B | 0.895 | — | — | 34.3 |
| Raw 4B | 0.738 | 0.651 | 0.635 | 29.4 |
| Raw 2B | 0.074 | 0.030 | 0.035 | — |
| **4B fine-tuned** | 0.9995 | 0.9965 | 1.000 | 23.4 |
| 4B fine-tuned + vision layers | 1.000 | 0.9961 | 1.000 | — |
| 2B fine-tuned | — | 0.9917 | 0.995 | 17.0 |
| 0.8B fine-tuned | — | 0.9856 | 0.995 | 16.1 |
| 4B fine-tuned, **merged** | — | 0.9957 | 1.000 | 14.7 |
| **2B fine-tuned, merged (frozen student)** | 0.9938 | 0.9943 | 1.000 | **10.6** |

Data size, 2B, unseen layout: 500 drawings 0.9904, 1 000 drawings 0.9917,
2 000 drawings 0.9939 (all 95 % intervals overlap).

**The takeaways, stated plainly:**

- **Image resolution matters a lot for raw models.** The raw 4B goes from
  0.456 at 1024 px to 0.738 at 2560 px; small text on an A3 sheet needs
  pixels.
- **Fine-tuning solves this task on synthetic drawings.** The 4B goes from
  0.738 to 0.9995 on the seen layout, and holds 0.9965 on a layout it never
  saw. Even the 0.8B reaches 0.986. The raw small models fail mostly on
  format (missing required fields), which training fixes first.
- **Training the vision encoder adds nothing here.** Same score, more cost.
- **More data barely helps.** 500 drawings already give the same score
  within error; the task is learned fast.
- **Speed at batch 1 is per-token overhead, not model size.** The 0.8B is
  only 6 % faster than the 2B. The biggest single speed-up was not a smaller
  model but **merging the LoRA into the weights**: 37 % faster for both 4B
  and 2B, with 195–197 of 200 answers byte-identical.
- **Compact output pays.** Training the model to answer in compact JSON
  halved the output length (≈ 480 tokens instead of ≈ 930), which is most of
  why the fine-tuned 4B is faster than the raw 4B.
- **The result: a 2B student** at 10.6 s per drawing and 0.994 on both the
  seen and an unseen layout, against 29.4 s and 0.738 / 0.651 for the raw
  4B. On `dev` it is +92 points over the raw 2B, +26 over the raw 4B and
  above the teacher (0.964); the gate itself is judged on `test`.

## P1.3: engines and 4-bit, measured on `dev`

The fine-tuned students were served three ways: plain PyTorch (batched),
vLLM in BF16, and vLLM with 4-bit weights (W4A16 GPTQ on Marlin kernels),
each at 1, 8 and 32 requests at once on the same 200 `dev` sheets.

- **vLLM gives the same answers.** 196–200 of 200 outputs are byte-identical
  to PyTorch. Critical F1 is unchanged (2B 0.9938, 4B 0.9995).
- **4-bit costs little accuracy.** Critical F1 drops 0.49 % (2B) and
  0.05 % (4B), inside the 1 % limit.
- **But the speed and memory targets are missed.** At 32 requests, 4-bit
  vLLM is 1.97× (2B) and 2.18× (4B) faster than batched PyTorch (target
  3.5×). With one request it needs 26 % and 33 % less GPU memory (target
  45 %). With one request, writing the ≈ 495-token answer takes most of
  the time, and 4-bit speeds that up (1.45× per token). But every sheet
  also costs about 1 s that 4-bit does not touch (image handling, the
  vision pass, reading the ≈ 5,500-token prompt), and throughput at 32
  requests levels off near 1 sheet/s. Which stage sets that limit is the
  question for `P2.1`. The embeddings and the vision tower stay 16-bit,
  which limits the memory saving.

What went wrong on the way: the first PyTorch runs silently lost their
fast DeltaNet kernels (an environment sync removed them). They were
caught in the run log, discarded and rerun. vLLM's memory budget needed
a fixed reserve at one request. The calibration cache was too large for
host RAM with the 4B until the image tensors were stored in BF16. The
official llm-compressor recipe (AWQ) did not fit in memory with the full
calibration set, and by arithmetic could not have reached 45 % anyway,
so it was skipped. Every step is in the
[P1.3 decision log](specs/p1-3-engine-quant.md#decision-log); numbers in
[`../artifacts/p1.3/`](../artifacts/p1.3/).

## P2.1: where the fixed second goes, traced

P1.3 left a question: every sheet costs about 1 s that 4-bit does not
touch, and 32 requests at once level off near 1 sheet/s. The suspects
were the CPU image work (decode, the image processor's "dynamic tiling",
the copy to the GPU) and the GPU's vision pass and prompt reading.
Nsight Systems recorded the served 4-bit model at 1 and 32 requests and
PyTorch at 1, and the image stages were also timed on their own.

- **The second is GPU work.** With one request, the vision encoder takes
  0.63 s of GPU time per sheet and reading the ≈ 5,500-token prompt
  0.27 s; image decode, tiling and the hand-off together ≈ 0.09 s. The
  stages add up to the measured latency (0.988) and to P1.3's fixed part
  (0.98).
- **At 32 requests the GPU never waits.** It is busy 99.7 % of the time;
  the CPU stages leave 20 ms of gaps in 68 s. Each sheet needs ≈ 1.06 s of
  GPU work, 59 % of it the vision encoder, which handles one image at a
  time. That is the 1 sheet/s ceiling.
- **So the image preparation is not the bottleneck.** Making it 3-5×
  faster, as `P2.2` plans, would save ≈ 60-70 ms of a 2.9 s request and
  nothing at 32 requests. The baseline for `P2.2` is fixed anyway
  (622 ms for 8 sheets); whether `P2.2` should aim at the vision encoder
  instead is an owner decision.

What went wrong on the way: the first list of traced functions named the
old vLLM model runner, so the probe saw nothing inside the engine; it was
corrected to the V2 runner. The first analysis compared every kernel
with every range and hung on 1.85 million kernels; it now uses binary
search. A summed CPU-time closure came out at 0.59, because the engine
works ahead of the GPU; stages are now counted in GPU kernel time.
`nsys stop` closes the ranges still open, which made the last request of
each trace look 0.1 s long; such ranges are now left out of durations
but still bound the window. Tracing slowed PyTorch by 32 % (its decode
loop is many small Python calls), so its CPU stage times come from the
untraced timing. The "every second request is slower" pattern in the
probe turned out to be the benchmark's order: clean and scan-damaged
sheets alternate, and damaged PNGs take twice as long to decode. Every
step is in the [P2.1 decision log](specs/p2-1-nsys-audit.md#decision-log).

## P2.2a: preparing the drawing on the GPU

Before the model sees a drawing, the server decodes the PNG, resizes it
slightly (1810 → 1824 rows) and cuts it into 18,240 small patches. P2.1
measured 622 ms for 8 drawings, almost all on one CPU core. The roadmap
asked for 3-5× faster with the same pixels.

- **The pixels had to be exactly the same.** The resize is done in 8-bit
  integer steps with fixed rounding, so "close" would be off by a whole
  grey level (0.008, eight times the allowed 0.001). The kernel copies
  that integer recipe exactly; a Python copy of it was first checked
  against the library on all 200 drawings.
- **The reference was not what we thought.** vLLM does not normalize the
  pixels on the CPU; it sends 8-bit patches (28 MB per drawing) and
  normalizes on the GPU. The plan had assumed 32-bit tensors (110 MB).
  The kernel was matched to the real path and the correction logged.
- **The result.** On all 200 `dev` drawings, the kernel's output is
  bit-identical to what the server produces: the 8-bit patches and the
  normalized 16-bit input of the encoder alike. Preparing 8 drawings
  went from 613-622 ms to 81 ms (7.6-7.7×), 32 drawings from 2.48 s to
  0.24 s. The kernel itself takes 0.11 ms per drawing; the PNG decode,
  now on 8 threads, is 80 % of what is left.
- **Less memory traffic, measured.** Once the GPU counters were enabled,
  Nsight Compute showed 500 MB moved on the GPU side for 8 drawings
  instead of 875 MB: the copy shrinks from 224 to 37 MB and the kernel
  reads 39 MB where vLLM's normalization read 226 MB.

As P2.1 predicted, this hardly changes a full request (≈ 3 % of it); it
was built because the roadmap asks for the kernel and the method of
proving it exact. Every step is in the
[P2.2 decision log](specs/p2-2-gpu-kernels.md#decision-log).

## P2.2b: 8-bit attention in the vision encoder

P2.1 showed where the GPU time goes at 32 requests: the vision encoder
takes 59 % of it, and 71 % of the encoder is one attention kernel already
running near the card's 16-bit limit. The only big lever left was cheaper
arithmetic: the RTX 3090 multiplies 8-bit integers about 2.3× faster than
16-bit numbers with 32-bit sums (178 against 77-79 trillion operations
per second, measured).

- **A probe first.** A published 8-bit attention (SageAttention) was
  timed on the encoder's real data, captured from two `dev` sheets: 9.8 ms
  per layer against FlashAttention's 18.3 ms. That cleared the 1.5× bar
  set before the run, so a kernel was worth writing.
- **Our own kernel.** Written in Triton, following SageAttention's
  method: K's mean is subtracted (exact under softmax), Q and K are
  rounded to 8-bit with one scale per token, Q·Kᵀ runs on the integer
  tensor cores, and P·V in 16-bit. Three rounds of tuning took it from
  1.59× to 1.79× faster than FlashAttention per layer, and it is a little
  more exact than the published one.
- **Served without touching vLLM.** A plugin replaces vLLM's
  vision-attention class by name. With the plugin passing through to
  FlashAttention, all 200 answers were byte-identical to P1.3, so any
  later change is the kernel's.
- **The result.** Inside the served encoder, attention went from 446 ms to
  227 ms per sheet (1.96×) and the whole encoder from 627 to 425 ms. On
  all 200 `dev` sheets the critical-field F1 stayed exactly at 0.988, at
  1 and at 32 requests; throughput rose 8 % at 1 request and 24 % at 32
  (0.85 → 1.05 sheets/s).

What went wrong on the way: the first 8-bit peak test read memory in a
poor order and understated the card (133 instead of 178); the first
plugin run printed nothing, because its logger sat outside vLLM's, so it
could not prove the plugin was active and was set aside; and the first
embedding check compared 8-bit with 16-bit only, which made small drifts
look large. Against an exact 32-bit encoder, 16-bit drifts almost as much
(mean similarity 0.984 against 0.983 for 8-bit). Every step is in the
[P2.2 decision log](specs/p2-2-gpu-kernels.md#decision-log).

## P1.0f: real drawings, labelled by two models

Everything before this was measured on drawings the project generated
itself. To learn whether the student reads a real drawing, the benchmark
needed real ones, with correct answers that nobody had to invent.

- **The source.** An openly licensed Zenodo record (CC BY 4.0, published
  2026-11-12): 100 students' part drawings in one PDF. Screening removed 4
  pages; a fixed seed split 80 of the rest into 20 `dev` and 60 `test`
  sheets.
- **Two independent labellers.** Claude (Opus 5.5) wrote label A for each
  sheet first, then GPT (`gpt-6.2-sol`) wrote label B, without seeing A.
  Both read only the images, never the PDF's text. For `test`, each label A
  ran in a fresh process that could do nothing but open the sheet's images.
- **Checks that do not trust the labellers.** Where the PDF has a text
  layer (67 sheets), every agreed value was searched for in it. Each of
  the 59 misses was explained: a value printed in another form ("6 HOLES"
  instead of "6x"), a symbol drawn as graphics, or a value the owner
  confirmed on the image.
- **The owner decides what the models disagree on.** 62 disagreement
  entries over both splits, each decided on a review page that showed the
  sheet, both labels and a third model's reading (Gemini Neon) as a hint.
- **A three-model sample check.** Opus, Sol and Neon checked the final
  records of 10 sheets line by line; the owner looked only where they
  disagreed. 0 errors in agreed items.
- **The result.** 2473 labelled items: 643 on `dev`, 1830 on `test`.

Two rules changed on the way, both decided by the owner. First, a thread's
tolerance class stays in the thread designation. Second, spacing is not a
reading error. Two careful readers wrote the same printed thread as
`M38x1.5` and `M38 x 1.5`, so evaluator 1.2.0 ignores whitespace in every
text comparison. That was decided before any model was scored on `test`.
Re-scoring all 48 stored `dev` results with it changed no number.

What went wrong on the way: a usage limit stopped label A at 44 of 60
sheets, and the run paused until it reset. Both labellers wrote a zero
tolerance as `-0.000` on two pages, which the format rejects; the owner
had it rewritten to `0.000`. The first `test` review page showed a
spelling difference as two unrelated questions, one "A has it, B does
not" and one the other way round; the owner noticed and the page was
rebuilt with each pair as one question. Every step is in the
[P1.0f decision log](specs/p1-0f-human-slice.md#decision-log).

## The first `test` scores

With P1.0 accepted, the `test` split opened: 540 sheets, 480 generated and
60 real. Each frozen setup is scored on it once, and nothing is changed
because of what it shows.

| Setup | All 540 | Generated (480) | Real (60) |
|---|---|---|---|
| Teacher `qwen3.8:27b` | 0.904 | 0.919 | 0.484 |
| Fine-tuned 4B (the comparison) | 0.913 | 0.933 | 0.350 |
| Fine-tuned 2B (the frozen student) | 0.892 | 0.916 | 0.282 |
| Raw 9B | 0.841 | 0.855 | 0.511 |
| Raw 4B | 0.659 | 0.671 | 0.404 |
| Raw 2B | 0.040 | 0.041 | 0.016 |

Critical-field F1. The 95 % intervals are in
[`../artifacts/test/summary.md`](../artifacts/test/summary.md).

- **The fine-tuning gate (P1.2) is met.** The student gains 85 points over
  the raw 2B (20 needed) and reaches 0.987 of the teacher (0.97 needed).
- **Real drawings are much harder.** On the generated sheets the student
  is as good as the teacher. On the real ones it scores 0.28 against the
  teacher's 0.48, and even the teacher is below 0.5. The likely reason:
  the generated training sheets taught the format and this project's
  templates, not real drafting habits. That is the next gap.
- **Fine-tuning gains about 25 points on the 4B too** (0.659 to 0.913),
  and the frozen 2B is 23 points above the raw 4B. The fine-tuned 4B is 2
  points above the 2B, with overlapping intervals, at about 40 % more time
  per sheet; the choice of the 2B (2026-11-28) holds.
- **On real drawings fine-tuning does not help.** The raw 4B scores 0.40
  on the 60 real sheets, the fine-tuned 4B 0.35 and the fine-tuned 2B
  0.28. The intervals overlap, so this does not prove that fine-tuning
  hurts, but the training on generated sheets clearly did not carry over.
  The fine-tuned 4B also gives a valid answer on fewer real sheets (60 %
  against 85 % raw).
- **The raw 9B is the best reader of real drawings.** It scores 0.51 on
  the 60 real sheets, above the teacher (0.48) and well above every
  fine-tuned student, though the intervals overlap (0.41–0.63). On the
  generated sheets it is 6 points below the 2B student and about three
  times slower per sheet. Size helps on real drawings; fine-tuning on
  generated ones, so far, does not.
- **The raw 2B still fails the format**, as on `dev`: only 5 % of its
  answers are valid. That is why the gate's "+20 points" was easy for the
  2B. The harder half of the gate was the teacher.
- **4-bit and 8-bit attention cost almost nothing on `test` either.**
  Both P1.3 and P2.2b runs first stopped on a rule: on a few real sheets the
  student repeats itself until the 4096-token answer limit, and a cut-off
  answer aborted the run. The owner decided (5 December) that such an
  answer counts as wrong and that the number of them is recorded. Scored
  that way, under the same benchmark client at 32 requests in parallel:

  | Setup | All 540 | Generated | Real | Cut-off answers |
  |---|---|---|---|---|
  | PyTorch full precision (E0) | 0.891 | 0.916 | 0.252 | 2 |
  | vLLM 4-bit (E2) | 0.888 | 0.913 | 0.234 | 4 |
  | E2 + 8-bit vision attention, 1 request at a time | 0.887 | 0.911 | 0.230 | 3 |
  | E2 + 8-bit vision attention, 32 in parallel | 0.886 | 0.911 | 0.234 | 3 |

  4-bit loses 0.33 % against full precision (P1.3 allows under 1 %), and
  8-bit attention loses 0.13 % and 0.20 % against 4-bit (P2.2b allows
  under 1 %). Both accuracy criteria are met on `test`. Every cut-off
  answer is on a real sheet, two to four of 60 per run, so they are a
  symptom of the real-drawing gap, not a problem of their own.

## P1.2r: why the students fail on real drawings, and one try at a fix

The idea came from the `test` scores above, so every choice was made on
`dev`, and the chosen fix was scored on `test` once.

- **The cause, found on the 20 real `dev` sheets.** The students learned
  two habits from the generated drawings. They write `96` where the sheet
  prints `96.00`; the evaluator counts the trailing zeros, and real CAD
  sheets print two decimals almost everywhere. They also put a thread
  class (`6H`) where the schema forbids it, so the whole answer is
  invalid. The generated sheets showed neither.
- **Two fixes, each trained once on the 2B.**
  - (a) A training-only drawing style (`iso_a3_t1`) with trailing zeros,
    thread classes, tolerance tables and blacked-out title cells, mixed
    half-and-half with the old training drawings.
  - (b) The old training with a quarter of the steps.

  On `dev`, (a) went from 0.095 to 0.305 on the 20 real sheets with no
  loss on generated ones; (b) gained nothing and lost 3 points on
  generated sheets. (a) was frozen. A second real `dev` set (MechAtlas)
  was planned to confirm the choice, but access was never granted and
  the owner dropped it.
- **On `test`, (a) does not help on real drawings.**

  | Setup | All 540 | Generated (480) | Real (60) |
  |---|---|---|---|
  | Fix (a) | 0.945 | 0.968 | 0.230 |
  | Frozen student | 0.892 | 0.916 | 0.282 |

  The 20-sheet `dev` gain did not carry over to the 60 real `test`
  sheets (the intervals overlap, 0.14–0.34 against 0.19–0.38). The gain on
  generated sheets is mostly the held-out inch template (0.70 → 0.92),
  which prints trailing zeros, the habit (a) was built to teach.
- **The lesson.** Twenty real sheets were too few to choose a fix: the
  plan said so, and the result shows it. Fixing two habits found on them
  does not make a model that reads real drawings; the raw 9B (0.51) and
  the teacher (0.48) remain the best on real sheets.
- **Closed (owner, 8 December).** The frozen student stays; fix (a) is
  kept as a documented result, not adopted. No further round, and
  training stays on generated drawings only.

## P1.4: what a sheet costs

GPU power had never been recorded, so both served setups were replayed on
the 200 `dev` sheets with `nvidia-smi` sampling every 200 ms. The replays
reproduced the committed runs (0.853 and 1.053 sheets/s, `dev` F1 0.9880
both), and under load the card sits at its 420 W limit: median 415 W in
both. With the measured speed, a cited U.S. electricity price and the card's
launch price written off over three years, 100,000 sheets cost about $5–6
locally ([`../artifacts/p1.4/unit-economics.md`](../artifacts/p1.4/unit-economics.md)).
The cheapest API compared costs about $41 at batch prices, flagship APIs
several thousand dollars; their accuracy on these drawings was not measured,
so this is a cost comparison only, and it only matters where the student is
accurate: in-domain sheets.

One measurement choice: the mean power over the replay (369 W) includes the
start-up and the tail of the last requests, which a long run hardly has, so
the median is used ([spec P1.4](specs/p1-4-publication.md#decision-log)).

## What to use, and when

- **A fixed, in-domain CAD template** (drawings like the ones the
  generator makes): the fine-tuned 2B student, served by vLLM in 4-bit
  (W4A16) with the opt-in 8-bit vision-attention plugin. It reads 0.91 on
  the 480 generated `test` sheets at about 1 sheet per second on one RTX
  3090 (P1.3 and P2.2b).
- **Real drawings in layouts nobody trained on**: the raw 9B is the
  strongest local model (0.511 on the 60 real `test` sheets, above the
  27B teacher's 0.484). Fine-tuning on generated drawings alone does not
  carry over to arbitrary human layouts; it needs in-domain training data,
  which this project does not use.


## What went wrong, and how it was caught

- **A silently broken adapter load.** transformers' `load_adapter` renamed
  the Qwen3.5 keys, left every LoRA weight at its initial value and only
  warned. The first evaluation of run 1 was therefore of the raw model: 161
  of 200 outputs were byte-identical to the raw `P1.1` run (0.735 against
  0.738). The loader was replaced by PEFT's, with a hard bit-exact check of
  every tensor, and the invalid run was moved out of `artifacts/`.

  **Upstream status (checked 2026-12-08)**
  - Claim: `load_adapter` on Qwen3.5 renames adapter keys (drops
    `language_model`) and only warns when every LoRA weight is missing;
    made on `huggingface/transformers@v5.5.0` with `peft` 0.22.0.
  - Newest release checked: `v5.27.0` (2026-12-07); default branch at
    `eb51461`.
  - Verdict: **UNVERIFIED**. The behaviour was not re-run on `v5.27.0`
    (that would mean installing it outside the locked environment). Read
    from the code: the `qwen3_5_text` rule that strips the
    `language_model` prefix is still in `conversion_mapping.py` (line 1495
    at `v5.27.0`; `WeightRenaming` at line 156 of `v5.5.0`), and missing
    adapter keys still go to `log_state_dict_report`, which warns
    (`integrations/peft.py` lines 339–349 at `v5.27.0`). No issue or PR
    found in `transformers` or `peft` for "load_adapter Qwen3.5", "load_adapter
    renamed keys", "adapter keys not loaded Qwen3.5" and similar searches.
  - Contribution path: not assessed; no issue or PR is planned.
  - Re-check before publishing if older than 30 days.
- **A label check blind to one font.** On the monospaced selection layout,
  the text-layer check could not join `4× ⌀9` into one string, so a wrong
  count went undetected in the mutation test. Fixed by printing `4×⌀9`;
  loosening the check instead broke an existing test, so it was reverted
  and the limit is documented.
- **A frame line falling off the page.** Under the ±2° scan rotation the
  selection layout's trim line left the sheet; the line was removed.
- **A wrong note in the log.** A "dirty tree" flag was read from the
  benchmark's build record instead of the run record; corrected in the log
  the next day.

## What this does not show yet

- **Only 60 real drawings.** The real-sheet numbers come from 60 `test`
  sheets from one source (students' part drawings), so their intervals are wide
  (student 0.19–0.38). They say the student is weak on real drawings, not
  by exactly how much on drawings in general. The synthetic labels were
  checked on 30 random sheets (2026-11-30, no errors found).
- **A fine-tuned model that reads real drawings.** Two habits are
  diagnosed and fixed (P1.2r), but the real-sheet score did not rise on
  `test`. The next idea, real drawings in training, needs a rule change.
- **The P1.3 gate is missed on throughput and memory.** The targets stay
  as written (owner decision); only its accuracy part is met, on `dev`
  and on `test`.

## Where to look

| What | Where |
|---|---|
| Gates | [`roadmap.md`](roadmap.md) |
| Cost per 100,000 sheets, its inputs and sources | [`../artifacts/p1.4/unit-economics.md`](../artifacts/p1.4/unit-economics.md), [`p1.4/unit-economics-inputs.json`](p1.4/unit-economics-inputs.json), [`specs/p1-4-publication.md`](specs/p1-4-publication.md) |
| Model cards | [`model-cards/`](model-cards/) |
| `test` results and gate verdicts | [`../artifacts/test/summary.md`](../artifacts/test/summary.md) (from `scripts/test_summary.py`) |
| Benchmark, generator, scan damage, frozen splits | [`specs/p1-0-*.md`](specs/) |
| Baselines and their decision log | [`specs/p1-1-baseline.md`](specs/p1-1-baseline.md), [`../artifacts/p1.1/dev/summary.md`](../artifacts/p1.1/dev/summary.md) |
| Fine-tuning, every run and decision | [`specs/p1-2-finetune.md`](specs/p1-2-finetune.md) |
| Selection layout | [`specs/p1-2a-selection-set.md`](specs/p1-2a-selection-set.md) |
| Real drawings: source, labelling, every decision | [`specs/p1-0f-human-slice.md`](specs/p1-0f-human-slice.md), [`../benchmarks/human/p1.0-human-v1/`](../benchmarks/human/p1.0-human-v1/) |
| Model choice | [`adr/0002-model-family.md`](adr/0002-model-family.md) |
| Metrics, predictions, timings | [`../artifacts/p1.2/`](../artifacts/p1.2/) |
| Engines, 4-bit, every serving run | [`specs/p1-3-engine-quant.md`](specs/p1-3-engine-quant.md), [`../artifacts/p1.3/`](../artifacts/p1.3/) |
| Traces, stage times, the audit | [`specs/p2-1-nsys-audit.md`](specs/p2-1-nsys-audit.md), [`../artifacts/p2.1/`](../artifacts/p2.1/) |
| Image-preparation kernel, parity, timing | [`specs/p2-2-gpu-kernels.md`](specs/p2-2-gpu-kernels.md), [`../artifacts/p2.2/prep/`](../artifacts/p2.2/prep/) |
| 8-bit attention: probe, kernel, served runs | [`specs/p2-2-gpu-kernels.md`](specs/p2-2-gpu-kernels.md), [`../artifacts/p2.2/`](../artifacts/p2.2/) |
