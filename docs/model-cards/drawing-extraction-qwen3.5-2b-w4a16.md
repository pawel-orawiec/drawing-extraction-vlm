---
license: apache-2.0
base_model: Pawora/drawing-extraction-qwen3.5-2b
pipeline_tag: image-text-to-text
library_name: vllm
tags:
  - technical-drawings
  - information-extraction
  - w4a16
  - gptq
  - compressed-tensors
---

# drawing-extraction-qwen3.5-2b-w4a16

The [fine-tuned 2B drawing reader](https://huggingface.co/Pawora/drawing-extraction-qwen3.5-2b) with
4-bit weights (W4A16, GPTQ) for serving with vLLM: configuration `E2` of gate
`P1.3` in the [`drawing-extraction-vlm`](https://github.com/pawel-orawiec/drawing-extraction-vlm) project. Read the BF16
card first: the same strengths and the same weakness on real drawings apply.

## Accuracy against BF16

| `test` split, critical-field F1 | All (540) | Generated (480) | Real (60) |
|---|---|---|---|
| BF16, PyTorch, 32 concurrent requests (E0) | 0.891 | 0.916 | 0.252 |
| This model, vLLM, 32 concurrent requests (E2) | 0.888 | 0.913 | 0.234 |
| This model + INT8 vision attention plugin | 0.886 | 0.911 | 0.234 |

4-bit loses 0.33 % of F1 against BF16 (gate `P1.3` asks for less than 1 %).
From [`artifacts/test/summary.md`](https://github.com/pawel-orawiec/drawing-extraction-vlm/blob/main/artifacts/test/summary.md).

## Speed and memory, one RTX 3090, `dev`

| Engine | Concurrent requests | Sheets/s | p50 s | Peak VRAM MiB |
|---|---|---|---|---|
| BF16, PyTorch (E0) | 32 | 0.433 | 76.13 | 22844 |
| This model, vLLM | 1 | 0.344 | 2.86 | 4422 |
| This model, vLLM | 32 | 0.853 | 33.43 | 8890 |
| + INT8 vision attention | 32 | 1.054 | 26.73 | – |

Gate `P1.3` asked for 3.5× the throughput of PyTorch BF16 and 45 % less
memory; this model reaches 1.97× and 25.8 %, recorded as missed. The time per
sheet is dominated by the vision encoder, which the 4-bit weights do not
change ([`docs/journey.md`](https://github.com/pawel-orawiec/drawing-extraction-vlm/blob/main/docs/journey.md), P2.1).

## Quantization

- llm-compressor 0.15.0 `oneshot`, `GPTQModifier`, scheme W4A16: INT4
  weights, symmetric, group 128, BF16 activations; compressed-tensors format
  (vLLM runs it with Marlin kernels).
- Quantized: the language model's `Linear` layers. Kept in BF16: `lm_head`,
  the vision encoder, token embeddings, the linear-attention (Gated DeltaNet)
  layers and the multi-token-prediction head.
- Calibration: 256 generated sheets (image, prompt and the generator's
  answer), seeds disjoint from the frozen benchmark (checked against its lock).
- Source: `model.safetensors` SHA-256 `5ceef146…` of the BF16 card.
  Why GPTQ and vLLM: [`docs/adr/0003-engine-and-quantization.md`](https://github.com/pawel-orawiec/drawing-extraction-vlm/blob/main/docs/adr/0003-engine-and-quantization.md).
- The RTX 3090 (Ampere, SM 8.6) has no FP8 tensor cores; nothing here uses FP8.

## How to use

```bash
vllm serve Pawora/drawing-extraction-qwen3.5-2b-w4a16 --max-model-len 9728 --max-num-seqs 32
```

Send each sheet as one image (2560 px long side) with the `extract-v3` prompt;
the project's client is `drawing-serve-bench` (`scripts/p1_3_serve.sh` starts
the server exactly as measured). The optional INT8 vision attention is a vLLM
plugin in [`plugins/vllm-int8-vitattn/`](https://github.com/pawel-orawiec/drawing-extraction-vlm/tree/main/plugins/vllm-int8-vitattn),
enabled with `DX_VIT_ATTN=int8`; it is not part of these weights.

## Licence

Apache-2.0, as the base model.
