"""Numerical parity against the PyTorch BF16 reference (AGENTS.md rule 2, spec P1.3).

For each of N `dev` sheets: the top-20 log-probabilities of the first answer
token (after the full prompt). E0 computes them from its own logits; vLLM
returns them with `max_tokens=1, logprobs, top_logprobs=20`. Tokens are matched
by their decoded text. Reported: the max abs error over the reference's
top-20 tokens that the other side also lists, how many are missing, and
whether the top-1 token agrees. The task-metric change over the full split
comes from the serving runs.
"""

from __future__ import annotations

import base64
import json
import urllib.request
from collections.abc import Sequence
from typing import Any

TOP = 20


def top_logprobs_torch(backend: Any, png: bytes, prompt: str, top: int = TOP) -> dict[str, float]:
    """E0: log-softmax of the logits at the last prompt position, top `top` tokens."""
    import io

    import torch
    from PIL import Image

    backend._load()
    image = Image.open(io.BytesIO(png)).convert("RGB")
    messages = [
        {
            "role": "user",
            "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}],
        }
    ]
    inputs = backend._processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False,
    ).to(backend._model.device)
    with torch.inference_mode():
        logits = backend._model(**inputs, logits_to_keep=1).logits[0, -1].float()
    logprobs = torch.log_softmax(logits, dim=-1)
    values, ids = logprobs.topk(top)
    tokenizer = backend._processor.tokenizer
    return {tokenizer.decode([int(i)]): float(v) for v, i in zip(values, ids, strict=True)}


def top_logprobs_vllm(
    url: str, png: bytes, prompt: str, model: str = "student", top: int = TOP
) -> dict[str, float]:
    image = "data:image/png;base64," + base64.b64encode(png).decode()
    body = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        "temperature": 0,
        "max_tokens": 1,
        "logprobs": True,
        "top_logprobs": top,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = urllib.request.Request(
        url + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=600) as resp:
        answer = json.load(resp)
    first = answer["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
    return {entry["token"]: float(entry["logprob"]) for entry in first}


def compare(
    reference: dict[str, dict[str, float]], other: dict[str, dict[str, float]]
) -> dict[str, Any]:
    """Per-sheet and overall agreement of two {sheet: {token: logprob}} maps."""
    if set(reference) != set(other):
        raise ValueError("the two runs cover different sheets")
    rows: list[dict[str, Any]] = []
    for sheet in sorted(reference):
        ref, oth = reference[sheet], other[sheet]
        shared = [t for t in ref if t in oth]
        errors = [abs(ref[t] - oth[t]) for t in shared]
        rows.append(
            {
                "sheet_id": sheet,
                "max_abs_error": max(errors) if errors else None,
                "missing_of_reference_top": len(ref) - len(shared),
                "top1_agrees": max(ref, key=ref.__getitem__) == max(oth, key=oth.__getitem__),
            }
        )
    errors_all = [r["max_abs_error"] for r in rows if r["max_abs_error"] is not None]
    return {
        "sheets": len(rows),
        "max_abs_error": max(errors_all) if errors_all else None,
        "top1_agreement": sum(r["top1_agrees"] for r in rows) / len(rows) if rows else None,
        "missing_tokens": sum(r["missing_of_reference_top"] for r in rows),
        "rows": rows,
    }


def first_sheets(sheet_ids: Sequence[str], n: int) -> list[str]:
    if n < 1 or n > len(sheet_ids):
        raise ValueError(f"need 1..{len(sheet_ids)} sheets, got {n}")
    return list(sheet_ids[:n])
