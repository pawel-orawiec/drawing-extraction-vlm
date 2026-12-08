# Notice: third-party material and provenance

The code, documentation and model cards of this repository are licensed under
the Apache License 2.0 ([`LICENSE`](LICENSE)). The material below is
third-party or third-party-derived and keeps its own terms. Checked
2026-12-08 for gate `P1.4` (spec [`docs/specs/p1-4-publication.md`](docs/specs/p1-4-publication.md)).

## Redistributed in this repository

| What | Where | Licence | Source and notes |
|---|---|---|---|
| Real drawings: 80 pages rasterised to PNG at build time, their labels and screening records | [`benchmarks/human/p1.0-human-v1/`](benchmarks/human/p1.0-human-v1/) | CC BY 4.0 | *Open Mechanical 3D Models Dataset: 100 Components in STEP/IGES Format*, Munguia, Zenodo, [10.5281/zenodo.24167336](https://doi.org/10.5281/zenodo.24167336), V1.0. The PDF itself is not committed; `drawing-human-slice fetch` downloads it and checks its hash. Changes and attribution: [`NOTICE.md` of the slice](benchmarks/human/p1.0-human-v1/NOTICE.md). |
| Fonts DejaVu Sans | [`src/drawing_extraction/synth/fonts/`](src/drawing_extraction/synth/fonts/) | Bitstream Vera / DejaVu licence | DejaVu 2.37, unmodified; licence text `LICENSE-DejaVu.txt` next to the font. |
| Fonts Noto Sans (Symbols, Symbols 2, Math, Italic) | same | SIL OFL 1.1 | Noto 20201225, unmodified; `OFL-Noto.txt`. |
| Fonts Liberation Sans and Mono | same | SIL OFL 1.1 | Liberation Fonts 2.1.5, unmodified; `LICENSE-Liberation.txt`. |
| Model outputs used as evaluation labels of the real drawings (Claude, GPT, Gemini checks) | `benchmarks/human/p1.0-human-v1/labels/`, `checks/` | — | Evaluation data only, never training data. The providers' terms were checked before the first call and quoted in the decision log of [spec P1.0f](docs/specs/p1-0f-human-slice.md). |
| List of 200 file paths of the MechAtlas dataset (no drawings) | [`benchmarks/human/p1.2r-mechatlas-v1/sample.json`](benchmarks/human/p1.2r-mechatlas-v1/sample.json) | CC BY 4.0 (dataset) | [`XUXU666/MechAtlas`](https://huggingface.co/datasets/XUXU666/MechAtlas) at revision `4df44919…`. A planned `dev` sample; the step was dropped (spec P1.2r) and no drawing of it was downloaded or used. |

Generated sheets (`p1.0-synthetic-v1`, training data and the train-only
template) are produced by this repository's generator and are covered by its
licence. No client, confidential or proprietary drawings are used anywhere.

## Models (not redistributed here)

| Model | Licence | Role |
|---|---|---|
| Qwen3.5-2B, Qwen3.5-4B, Qwen3.5-9B (Hugging Face, revisions in [ADR 0002](docs/adr/0002-model-family.md)) | Apache-2.0 | raw baselines; 2B and 4B are the fine-tuned students |
| Qwen3.8-27B Q4_K_M via ollama | Apache-2.0 | teacher: the reference the student is compared with; its outputs are not training data (labels come from the generator, spec P1.2) |

The fine-tuned student (merged 2B, BF16 and W4A16) is a derivative of
Qwen3.5-2B under Apache-2.0, published as
[`Pawora/drawing-extraction-qwen3.5-2b`](https://huggingface.co/Pawora/drawing-extraction-qwen3.5-2b)
and [`Pawora/drawing-extraction-qwen3.5-2b-w4a16`](https://huggingface.co/Pawora/drawing-extraction-qwen3.5-2b-w4a16);
its cards are in [`docs/model-cards/`](docs/model-cards/).

## Software dependencies (installed by `uv`, not redistributed)

Licences as stated in the installed packages' metadata (2026-12-08):

| Package | Version | Licence |
|---|---|---|
| jsonschema | 4.26.0 | MIT |
| numpy | 2.5.5 | BSD-3-Clause and bundled permissive licences |
| pillow | 13.0.0 | MIT-CMU |
| pypdfium2 (with PDFium) | 5.15.2 | BSD-3-Clause, Apache-2.0 |
| reportlab | 5.1.0 | BSD |
| torch / torchvision | 2.10.0 / 0.25.0 | BSD-3-Clause / BSD |
| transformers, peft, accelerate | 5.5.0, 0.22.0, 1.16.0 | Apache-2.0 |
| triton | 3.6.0 (3.8.0 in the vLLM environment) | MIT |
| vllm, compressed-tensors | 0.33.0, 0.17.0 | Apache-2.0 |
| llm-compressor (W4A16 GPTQ, separate environment, [ADR 0003](docs/adr/0003-engine-and-quantization.md)) | 0.15.0 | Apache-2.0 |
