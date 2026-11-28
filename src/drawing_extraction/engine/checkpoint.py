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


def save_merged_checkpoint(
    model_id: str,
    revision: str,
    adapter: Path,
    output: Path,
    provenance: dict[str, Any],
) -> dict[str, Any]:
    """Merge `adapter` into the base on the CPU, save to `output`, verify, write the card."""
    import torch
    import transformers
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if output.exists() and any(output.iterdir()):
        raise BackendError(f"{output} exists and is not empty; refusing to overwrite")
    merged = load_student_model(model_id, revision=revision, adapter=adapter, merge_adapter=True)
    processor = AutoProcessor.from_pretrained(  # type: ignore[no-untyped-call,unused-ignore]
        model_id, revision=revision
    )
    output.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(output), safe_serialization=True)
    processor.save_pretrained(str(output))
    shutil.copyfile(hf_hub_download(model_id, "LICENSE", revision=revision), output / "LICENSE")

    reloaded: Any = AutoModelForImageTextToText.from_pretrained(str(output), dtype=torch.bfloat16)
    problems = tensor_mismatches(merged.state_dict(), reloaded.state_dict())
    if problems:
        raise BackendError(f"saved checkpoint differs ({len(problems)}): {problems[:3]}")

    card = {
        "kind": "merged_checkpoint",
        "base_model": model_id,
        "base_revision": revision,
        "adapter": adapter_identity(adapter),
        "license": "apache-2.0 (base model license file copied as LICENSE)",
        "dtype": "bfloat16",
        "verified": "every tensor bit-identical to the in-memory merged model after reload",
        "tensors": len(merged.state_dict()),
        "files_sha256": file_hashes(output),
        "engine_version": {"torch": torch.__version__, "transformers": transformers.__version__},
        **provenance,
    }
    (output / CHECKPOINT_CARD).write_text(json.dumps(card, indent=1) + "\n")
    return card
