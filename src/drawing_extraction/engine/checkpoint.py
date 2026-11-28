"""Save the merged student as a plain Hugging Face checkpoint (spec P1.3, "Model").

All P1.3 engines load the same bytes. The saved checkpoint is reloaded and every
tensor is compared with the in-memory merged model; any difference is an error.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from drawing_extraction.baseline.backends import (
    BackendError,
    adapter_identity,
    load_student_model,
)

CHECKPOINT_CARD = "checkpoint.json"


def file_hashes(directory: Path) -> dict[str, str]:
    """SHA-256 of every file below `directory` (relative paths, sorted), card excluded."""
    hashes = {}
    for path in sorted(p for p in directory.rglob("*") if p.is_file()):
        rel = path.relative_to(directory).as_posix()
        if rel == CHECKPOINT_CARD:
            continue
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                digest.update(block)
        hashes[rel] = digest.hexdigest()
    return hashes


def tensor_mismatches(expected: dict[str, Any], actual: dict[str, Any]) -> list[str]:
    """Names missing on either side or whose tensors differ (dtype, shape or any bit)."""
    import torch

    problems = [f"{k}: missing after reload" for k in sorted(expected.keys() - actual.keys())]
    problems += [f"{k}: unexpected after reload" for k in sorted(actual.keys() - expected.keys())]
    for key in sorted(expected.keys() & actual.keys()):
        a, b = expected[key], actual[key]
        if a.dtype != b.dtype or a.shape != b.shape or not torch.equal(a, b):
            problems.append(f"{key}: differs")
    if not expected:
        problems.append("model holds no tensors")
    return problems


# Files copied unchanged from the base snapshot; the weights are written anew.
_SKIP_FROM_BASE = (".gitattributes", "model.safetensors.index.json")
_EXTRA_BASE_PREFIX = "mtp."  # multi-token-prediction head: not loaded by transformers, kept as is


def checkpoint_tensors(base: dict[str, Any], merged: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """Tensors to save under the base checkpoint's own names, and how many changed.

    Every base name is kept. `mtp.*` tensors come from the base unchanged (the
    student never loads them); every other name must exist in the merged model
    with the same shape. A base tensor stored in another dtype (FP32) is kept
    as is when the merged value equals it rounded to that dtype. The only merged
    name allowed beyond the base is a tied `lm_head.weight` equal to the
    embedding. Raises BackendError otherwise, so a renamed or missing key can
    never be saved silently.
    """
    import torch

    problems: list[str] = []
    out: dict[str, Any] = {}
    changed = 0
    for key, ref in base.items():
        if key.startswith(_EXTRA_BASE_PREFIX):
            out[key] = ref
            continue
        new = merged.get(key)
        if new is None:
            problems.append(f"{key}: not in the merged model")
        elif new.shape != ref.shape:
            problems.append(f"{key}: shape {tuple(new.shape)} != {tuple(ref.shape)}")
        elif new.dtype != ref.dtype:
            # Loading with dtype=bfloat16 rounds the base's FP32 tensors (Qwen3.5: the
            # DeltaNet A_log and norm weights). If the merge did not touch them, the
            # base value is kept in its own precision; anything else is an error.
            if torch.equal(new.detach().cpu(), ref.to(new.dtype)):
                out[key] = ref
            else:
                problems.append(f"{key}: {new.dtype} differs from the base {ref.dtype}")
        else:
            out[key] = new.detach().cpu().contiguous()
            changed += not torch.equal(out[key], ref)
    for key in sorted(merged.keys() - base.keys()):
        embed = next((v for k, v in merged.items() if k.endswith("embed_tokens.weight")), None)
        tied = key == "lm_head.weight" and embed is not None and torch.equal(merged[key], embed)
        if not tied:
            problems.append(f"{key}: not in the base checkpoint")
    if not base:
        problems.append("base checkpoint holds no tensors")
    if problems:
        raise BackendError(f"merged names do not match the base ({len(problems)}): {problems[:3]}")
    return out, changed


def save_merged_checkpoint(
    model_id: str,
    revision: str,
    adapter: Path,
    output: Path,
    provenance: dict[str, Any],
) -> dict[str, Any]:
    """Merge `adapter` into the base on the CPU, save to `output`, verify, write the card.

    Not `save_pretrained`: with PEFT-merged Qwen3.5, transformers 5.5 writes mangled
    names (`model.language_model.language_model...`) that only transformers reads back.
    The weights are written under the base checkpoint's names instead, and every other
    file is copied from the base snapshot.
    """
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from safetensors.torch import save_file
    from transformers import AutoModelForImageTextToText

    if output.exists() and any(output.iterdir()):
        raise BackendError(f"{output} exists and is not empty; refusing to overwrite")
    snapshot = Path(snapshot_download(model_id, revision=revision))
    base: dict[str, Any] = {}
    for shard in sorted(snapshot.glob("*.safetensors")):
        with safe_open(str(shard), framework="pt") as f:  # type: ignore[no-untyped-call,unused-ignore]
            for key in f.keys():  # noqa: SIM118 (safe_open is not a mapping)
                base[key] = f.get_tensor(key)
    merged = load_student_model(model_id, revision=revision, adapter=adapter, merge_adapter=True)
    state = merged.state_dict()
    tensors, changed = checkpoint_tensors(base, state)

    output.mkdir(parents=True, exist_ok=True)
    for path in sorted(snapshot.iterdir()):
        if path.suffix != ".safetensors" and path.name not in _SKIP_FROM_BASE:
            shutil.copyfile(path, output / path.name)  # follows the cache symlinks
    save_file(tensors, str(output / "model.safetensors"), metadata={"format": "pt"})

    reloaded: Any = AutoModelForImageTextToText.from_pretrained(str(output), dtype=torch.bfloat16)
    problems = tensor_mismatches(state, reloaded.state_dict())
    if problems:
        raise BackendError(f"saved checkpoint differs ({len(problems)}): {problems[:3]}")

    card = {
        "kind": "merged_checkpoint",
        "base_model": model_id,
        "base_revision": revision,
        "adapter": adapter_identity(adapter),
        "license": "apache-2.0 (base model license file copied as LICENSE)",
        "dtype": "bfloat16",
        "layout": "base checkpoint names; non-weight files copied from the base snapshot; "
        "mtp.* tensors copied unchanged from the base",
        "verified": "names, shapes and dtypes equal the base checkpoint; after reload every "
        "tensor is bit-identical to the in-memory merged model",
        "tensors": len(tensors),
        "tensors_changed_by_merge": changed,
        "files_sha256": file_hashes(output),
        "engine_version": {"torch": torch.__version__, "transformers": transformers.__version__},
        **provenance,
    }
    (output / CHECKPOINT_CARD).write_text(json.dumps(card, indent=1) + "\n")
    return card
