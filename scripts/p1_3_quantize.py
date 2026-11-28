"""P1.3 E2: W4A16 GPTQ of the merged student with llm-compressor (spec P1.3, ADR 0003).

Run in the quant environment (scripts/p1_3_env.sh quant):
  /data/drawing-extraction-vlm/envs/quant/bin/python scripts/p1_3_quantize.py \
      CKPT_DIR CALIB_DIR OUT_DIR [RECIPE]

RECIPE `spec` (default, E2 as accepted): GPTQ only, every `linear_attn`
projection BF16. RECIPE `official`: the llm-compressor Qwen3.x W4A16 recipe
(AWQ with duo scaling "both", then GPTQ; only DeltaNet `in_proj_a` /
`in_proj_b` stay BF16), first logged variant (spec P1.3 decision log),
same calibration data.

Calibration samples are what the model sees at inference: the calibration
sheet resized to 2560 px with the harness's own resize, the `extract-v3`
prompt, and the generator's answer (from `drawing-train-data`, seeds from
1 500 000, contamination-guarded). `dev`, the selection set and `test` are
never used. Writes OUT_DIR/quantization.json with the recipe, data and versions.
"""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from drawing_extraction.baseline import load_prompt, prompt_sha256
from drawing_extraction.baseline.image import resize_long_side

LONG_SIDE = 2560
SAMPLES = 256
IGNORE = [
    "lm_head",
    "re:.*visual.*",  # vision tower stays BF16
    "re:.*embed_tokens$",  # tied with lm_head
    "re:.*linear_attn.*",  # Gated DeltaNet projections stay BF16 (spec P1.3)
    "re:^mtp.*",
]
IGNORE_OFFICIAL = [
    "re:visual.*",
    "re:model.visual.*",
    "re:.*lm_head",
    "re:.*embed_tokens$",
    "re:.*linear_attn\\.in_proj_a$",
    "re:.*linear_attn\\.in_proj_b$",
    "re:^mtp.*",
]


class CalibrationSet(torch.utils.data.Dataset[dict[str, torch.Tensor]]):
    def __init__(self, root: Path, processor: Any, prompt: str) -> None:
        rows = [json.loads(line) for line in (root / "train.jsonl").read_text().splitlines()]
        self.rows, self.root, self.processor, self.prompt = rows[:SAMPLES], root, processor, prompt
        if len(self.rows) < SAMPLES:
            raise SystemExit(f"need {SAMPLES} calibration sheets, found {len(self.rows)}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        import io

        row = self.rows[i]
        png = resize_long_side((self.root / row["image"]).read_bytes(), LONG_SIDE)
        image = Image.open(io.BytesIO(png)).convert("RGB")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": self.prompt},
                ],
            },
            {"role": "assistant", "content": [{"type": "text", "text": row["target"]}]},
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
        )
        out = {k: v for k, v in inputs.items() if isinstance(v, torch.Tensor)}
        # The vision patch embedding casts pixels to its BF16 weight dtype first
        # (Qwen3_5VisionPatchEmbed.forward), so storing them as BF16 is bit-identical
        # and halves the calibration cache (107 -> 53 MiB per sheet at 2560 px).
        out["pixel_values"] = out["pixel_values"].to(torch.bfloat16)
        return out


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _git() -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()

    dirty = bool(run("status", "--porcelain", "--untracked-files=no"))
    return {"git_commit": run("rev-parse", "HEAD"), "git_dirty": dirty}


def main() -> int:
    import compressed_tensors
    import llmcompressor
    import transformers
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import GPTQModifier
    from llmcompressor.modifiers.transform.awq import AWQModifier
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    ckpt, calib, out = (Path(a) for a in sys.argv[1:4])
    recipe_name = sys.argv[4] if len(sys.argv) > 4 else "spec"
    if recipe_name not in ("spec", "official"):
        raise SystemExit(f"unknown recipe {recipe_name!r}")
    if out.exists():
        raise SystemExit(f"{out} exists; refusing to overwrite")
    card_in = json.loads((ckpt / "checkpoint.json").read_text())
    calib_card = json.loads((calib / "dataset.json").read_text())
    prompt = load_prompt("extract-v3")
    if calib_card["prompt_sha256"] != prompt_sha256(prompt):
        raise SystemExit("calibration set was built with another prompt")

    processor = AutoProcessor.from_pretrained(str(ckpt))
    model = Qwen3_5ForConditionalGeneration.from_pretrained(str(ckpt), dtype=torch.bfloat16)
    data = CalibrationSet(calib, processor, prompt)
    loader = torch.utils.data.DataLoader(data, batch_size=None, shuffle=False)
    ignore = IGNORE if recipe_name == "spec" else IGNORE_OFFICIAL
    recipe: Any = GPTQModifier(targets="Linear", scheme="W4A16", ignore=ignore)
    if recipe_name == "official":
        # AWQ keeps its layer-input cache on the GPU; offloading it to CPU needed
        # more than the 31 GB of RAM. Fits with fla-core's DeltaNet kernels.
        recipe = [AWQModifier(duo_scaling="both"), recipe]
    start = time.time()
    oneshot(
        model=model,
        processor=processor,
        dataset=loader,
        recipe=recipe,
        num_calibration_samples=SAMPLES,
        sequential_targets=["Qwen3_5DecoderLayer"],
    )
    seconds = time.time() - start
    out.mkdir(parents=True)
    model.save_pretrained(str(out), save_compressed=True)
    processor.save_pretrained(str(out))
    for name in ("LICENSE", "chat_template.jinja", "preprocessor_config.json"):
        if (ckpt / name).is_file() and not (out / name).exists():
            shutil.copyfile(ckpt / name, out / name)

    card = {
        "kind": "w4a16_checkpoint",
        "source_checkpoint": str(ckpt),
        "source_model_sha256": card_in["files_sha256"]["model.safetensors"],
        "method": "llm-compressor oneshot "
        + (
            "GPTQModifier"
            if recipe_name == "spec"
            else "AWQModifier(duo_scaling=both) + GPTQModifier"
        )
        + ", scheme W4A16 (INT4 weights, symmetric, group 128, BF16 activations), "
        "compressed-tensors format",
        "recipe": {"name": recipe_name, "targets": "Linear", "scheme": "W4A16", "ignore": ignore},
        "sequential_targets": ["Qwen3_5DecoderLayer"],
        "calibration": {
            "dataset": str(calib),
            "samples": SAMPLES,
            "seeds": calib_card["seeds"],
            "contamination_guard": calib_card["contamination_guard"],
            "long_side_px": LONG_SIDE,
            "prompt": "extract-v3",
            "prompt_sha256": prompt_sha256(prompt),
            "content": "image + prompt + generator answer (assistant turn)",
        },
        "seconds": round(seconds, 1),
        "versions": {
            "llmcompressor": llmcompressor.__version__,
            "compressed-tensors": compressed_tensors.__version__,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        "files_sha256": {p.name: _sha256(p) for p in sorted(out.iterdir()) if p.is_file()},
        **_git(),
        "host": {"machine": platform.machine(), "python": platform.python_version()},
        "command": ["scripts/p1_3_quantize.py", *sys.argv[1:]],
    }
    # serve-bench and the checkpoint card share one file name
    (out / "checkpoint.json").write_text(json.dumps(card, indent=1) + "\n")
    print(f"quantized in {seconds:.0f} s -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
