"""P2.2a gate point 1 (spec docs/specs/p2-2-gpu-kernels.md, part A, method 5).

For every `dev` sheet, as the prep bench feeds it (PNG resized to 2560 px):

- reference: the served path, vLLM 0.33.0's renderer `_process_multimodal`
  (`VllmPrep`): uint8 `pixel_values`, `image_grid_thw`, prompt tokens; then
  vLLM's own GPU input norm (`fused_mm_input_norm_triton` with the weights
  `FusedMMInputNorm` builds from the processor config) in BF16 (what the
  encoder consumes) and FP32;
- ours: `GpuPrep.prepare_one` in uint8, BF16 and FP32 (with the kernel's own
  normalization constants, so they are checked against the config too).

Reports per sheet and overall: max absolute error and differing elements of
each output, grid and prompt-token equality, and the sha256 of the reference
uint8 tensor (saved compressed to REF_DIR when given).

Run with the vLLM env Python:
  PYTHONPATH=src /data/drawing-extraction-vlm/envs/vllm/bin/python \
    scripts/p2_2a_parity.py CKPT OUT.json [REF_DIR]
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from drawing_extraction.baseline import load_prompt
from drawing_extraction.baseline.image import resize_long_side
from drawing_extraction.engine.prep_backends import GpuPrep, VllmPrep
from drawing_extraction.evaluate import load_benchmark

BENCH = Path("build/benchmarks/p1.0-dev")
ATOL = 1e-3


def provenance(argv: list[str], script: str = "scripts/p2_2a_parity.py") -> dict[str, Any]:
    def run(*cmd: str) -> str:
        return subprocess.run(cmd, capture_output=True, text=True, check=False).stdout.strip()

    gpus = [
        g.strip()
        for g in run(
            "nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"
        ).splitlines()
        if g.strip()
    ]
    on_3090 = platform.machine() == "x86_64" and any("RTX 3090" in g for g in gpus)
    return {
        "git_commit": run("git", "rev-parse", "HEAD"),
        "git_dirty": bool(run("git", "status", "--porcelain", "--untracked-files=no")),
        "platform": "rtx3090_server" if on_3090 else "unknown",
        "gpus": gpus,
        "cuda": torch.version.cuda,
        "command": [script, *argv],
    }


def errors(ours: torch.Tensor, ref: torch.Tensor) -> dict[str, Any]:
    d = (ours.float() - ref.float()).abs()
    return {"max_abs": d.max().item(), "differing": int((ours != ref).sum().item())}


def main(argv: list[str]) -> int:
    ckpt, out = Path(argv[0]), Path(argv[1])
    ref_dir = Path(argv[2]) if len(argv) > 2 else None
    if out.exists():
        raise SystemExit(f"{out} exists; results are never overwritten")
    from vllm.model_executor.layers.fusion.mm_input_norm import (
        _load_norm_params,
        fused_mm_input_norm_triton,
    )

    prompt = load_prompt("extract-v3")
    ref_path = VllmPrep(ckpt)
    ref_path._load()
    ours = GpuPrep(ckpt, dtype="uint8")
    ours._load()
    params = _load_norm_params(ref_path._renderer.model_config)
    mean = torch.tensor(params.image_mean, dtype=torch.float32)
    std = torch.tensor(params.image_std, dtype=torch.float32)
    weight = (params.rescale_factor / std).cuda()
    bias = (-mean / std).cuda()
    from vllm.multimodal.media.image import ImageMediaIO

    media = ImageMediaIO(image_mode="RGB")
    sheets = [s.sheet_id for s in load_benchmark(BENCH, split="dev").sheets]
    if os.environ.get("DX_PARITY_LIMIT"):  # smoke runs only
        sheets = sheets[: int(os.environ["DX_PARITY_LIMIT"])]
    if ref_dir:
        ref_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    start = time.time()
    for n, sid in enumerate(sheets):
        png = resize_long_side((BENCH / "sheets" / sid / "sheet.png").read_bytes(), 2560)
        image = media.load_base64("image/png", base64.b64encode(png).decode()).media
        res = ref_path._renderer._process_multimodal(
            ref_path._prompt_ids(prompt), {"image": image}, None, None
        )
        item = res["mm_kwargs"]["image"][0]
        ref_u8 = item["pixel_values"].data
        ref_grid = tuple(int(v) for v in item["image_grid_thw"].data.tolist())
        ref_tokens = list(res["prompt_token_ids"])
        if ref_u8.dtype != torch.uint8:
            raise SystemExit(f"served pixel_values are {ref_u8.dtype}, expected uint8")
        ref_gpu = ref_u8.cuda()
        ref_norm = {}
        for name, dtype in (("bfloat16", torch.bfloat16), ("float32", torch.float32)):
            y = torch.empty(ref_gpu.shape, dtype=dtype, device="cuda")
            fused_mm_input_norm_triton(
                ref_gpu.view(ref_gpu.shape[0], 3, -1), y.view(y.shape[0], 3, -1), weight, bias
            )
            ref_norm[name] = y
        mine_u8, grid, tokens = ours.prepare_one(png, prompt)
        row: dict[str, Any] = {
            "sheet_id": sid,
            "grid_equal": grid == ref_grid,
            "grid": list(ref_grid),
            "tokens_equal": tokens == ref_tokens,
            "prompt_tokens": len(ref_tokens),
            "reference_uint8_sha256": hashlib.sha256(ref_u8.numpy().tobytes()).hexdigest(),
            "uint8": errors(mine_u8, ref_gpu) if mine_u8.shape == ref_gpu.shape else None,
        }
        for name in ("bfloat16", "float32"):
            mine, _, _ = ours.prepare_one(png, prompt, name)  # our own norm constants
            ok = mine.shape == ref_norm[name].shape
            row[name] = errors(mine, ref_norm[name]) if ok else None
        rows.append(row)
        if ref_dir:
            np.savez_compressed(ref_dir / f"{sid}.npz", pixel_values=ref_u8.numpy())
        if (n + 1) % 20 == 0:
            print(f"{n + 1}/{len(sheets)} sheets, {time.time() - start:.0f} s", flush=True)

    def worst(key: str) -> float | None:
        vals = [r[key]["max_abs"] for r in rows if r[key] is not None]
        return max(vals) if len(vals) == len(rows) else None

    summary = {
        "sheets": len(rows),
        "grid_equal": sum(r["grid_equal"] for r in rows),
        "tokens_equal": sum(r["tokens_equal"] for r in rows),
        "prompt_tokens": sorted({r["prompt_tokens"] for r in rows}),
        "max_abs": {k: worst(k) for k in ("uint8", "bfloat16", "float32")},
        "differing_elements": {
            k: sum(r[k]["differing"] for r in rows if r[k])
            for k in ("uint8", "bfloat16", "float32")
        },
        "atol": ATOL,
    }
    summary["gate_point_1"] = bool(
        summary["grid_equal"] == len(rows)
        and all(v is not None and v <= ATOL for v in summary["max_abs"].values())
    )
    header = {
        "kind": "p2.2a-parity",
        "spec": "docs/specs/p2-2-gpu-kernels.md",
        "split": "dev",
        "benchmark": str(BENCH),
        "long_side_px": 2560,
        "prompt": "extract-v3",
        "reference": "vLLM 0.33.0 renderer _process_multimodal (uint8 pixel_values) + "
        "fused_mm_input_norm_triton (FusedMMInputNorm weights)",
        "norm_params": params._asdict(),
        "backend": ours.describe(),
        "reference_dir": str(ref_dir) if ref_dir else None,
        **provenance(argv),
        "summary": summary,
        "sheets": rows,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(header, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
