"""Spec P2.2 part B: INT8 vision-encoder attention against exact FP32 and PyTorch BF16 attention.

GPU tests skip without CUDA. The captured-layer test also needs the probe's
captures (/data/drawing-extraction-vlm/p2.2/capture, or P22_CAPTURE).
"""

from __future__ import annotations

import itertools
import json
import os
from pathlib import Path
from typing import Any

import pytest

from drawing_extraction.kernels import vllm_plugin

torch = pytest.importorskip("torch")
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
CAPTURE = Path(os.environ.get("P22_CAPTURE", "/data/drawing-extraction-vlm/p2.2/capture"))


def test_plugin_mode_defaults_to_flash_attention(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DX_VIT_ATTN", raising=False)
    assert vllm_plugin.mode() == "fa"
    monkeypatch.setenv("DX_VIT_ATTN", "int8")
    assert vllm_plugin.mode() == "int8"
    monkeypatch.setenv("DX_VIT_ATTN", "fp8")
    with pytest.raises(ValueError):
        vllm_plugin.mode()


def _errors(x: Any, ref: Any) -> dict[str, float]:
    d = (x.float() - ref).abs()
    tok = torch.nn.functional.cosine_similarity(x.float().flatten(1), ref.flatten(1), dim=-1)
    return {
        "max_abs": d.max().item(),
        "mean_abs": d.mean().item(),
        "cos_worst_token": tok.min().item(),
    }


def _sdpa_bf16(q: Any, k: Any, v: Any, cu: list[int]) -> Any:
    out = torch.empty_like(q)
    for a, b in itertools.pairwise(cu):
        qh, kh, vh = (x[a:b].transpose(0, 1)[None] for x in (q, k, v))
        out[a:b] = torch.nn.functional.scaled_dot_product_attention(qh, kh, vh)[0].transpose(0, 1)
    return out


def _packed(lengths: list[int], heads: int, dim: int, seed: int) -> tuple[Any, ...]:
    """q, k contiguous (tokens, heads, dim); v a strided view of a fused qkv buffer, as in vLLM."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    total = sum(lengths)
    qkv = torch.randn(total, 3, heads, dim, device="cuda", generator=gen, dtype=torch.float32)
    qkv[:, 1] += 2.0 * torch.randn(1, heads, dim, device="cuda", generator=gen)  # a shared K offset
    qkv = qkv.to(torch.bfloat16)
    cu = torch.tensor(
        [0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32, device="cuda"
    )
    return qkv[:, 0].contiguous(), qkv[:, 1].contiguous(), qkv[:, 2], cu


@gpu
@pytest.mark.parametrize(
    ("lengths", "heads", "dim"),
    [
        ([1], 2, 64),
        ([77], 4, 64),
        ([1000], 16, 64),
        ([300, 1, 129, 700], 16, 64),
        ([256, 255], 8, 128),
    ],
)
def test_int8_attention_matches_exact_attention(lengths: list[int], heads: int, dim: int) -> None:
    from drawing_extraction.kernels.int8_attention import int8_attention, reference_attention

    q, k, v, cu = _packed(lengths, heads, dim, seed=sum(lengths))
    got = int8_attention(q, k, v, cu, max(lengths))
    assert got.shape == q.shape and got.dtype == q.dtype
    ref = reference_attention(q, k, v, cu)
    e8, e16 = _errors(got, ref), _errors(_sdpa_bf16(q, k, v, cu.tolist()), ref)
    assert e8["cos_worst_token"] > 0.995, (e8, e16)
    assert e8["mean_abs"] < 10 * e16["mean_abs"] + 1e-3, (e8, e16)


@gpu
def test_images_do_not_attend_to_each_other() -> None:
    """Changing the second image leaves the first image's output bit-identical."""
    from drawing_extraction.kernels.int8_attention import int8_attention, k_means

    q, k, v, cu = _packed([200, 300], 4, 64, seed=1)
    q2, k2, v2 = (x.clone() for x in (q, k, v))
    for x in (q2, k2, v2):
        x[200:] = torch.randn_like(x[200:], dtype=torch.float32).to(x.dtype)
    a = int8_attention(q, k, v, cu, 300)
    b = int8_attention(q2, k2, v2, cu, 300)
    assert torch.equal(a[:200], b[:200]) and not torch.equal(a[200:], b[200:])
    means = k_means(k, cu)
    assert torch.allclose(means[0], k[:200].float().mean(0), atol=1e-5)
    assert torch.allclose(means[1], k[200:].float().mean(0), atol=1e-5)


@gpu
def test_smoothing_k_is_exact_under_softmax() -> None:
    """A shared offset added to every key changes nothing once K is smoothed."""
    from drawing_extraction.kernels.int8_attention import int8_attention

    q, k, v, cu = _packed([500], 4, 64, seed=2)
    shifted = (k.float() + 3.0).to(torch.bfloat16)
    a = int8_attention(q, k, v, cu, 500).float()
    b = int8_attention(q, shifted, v, cu, 500).float()
    assert (a - b).abs().max().item() < 0.05


def _captured_layers() -> list[Path]:
    meta = CAPTURE / "capture.json"
    if not meta.exists():
        return []
    sheets = json.loads(meta.read_text())["sheets"]
    return [CAPTURE / sid / name for sid, s in sheets.items() for name in sorted(s["sha256"])]


@gpu
@pytest.mark.skipif(not _captured_layers(), reason="needs the P2.2b probe captures")
def test_captured_encoder_layers() -> None:
    """Every captured layer of both probe sheets: error within the probe's sageattn envelope."""
    from safetensors.torch import load_file

    from drawing_extraction.kernels.int8_attention import int8_attention, reference_attention

    worst = 1.0
    for f in _captured_layers():
        t = load_file(str(f), device="cuda")
        q, k, v = (
            t[n].transpose(0, 1).contiguous() for n in ("q", "k", "v")
        )  # (tokens, heads, dim)
        n = q.shape[0]
        cu = torch.tensor([0, n], dtype=torch.int32, device="cuda")
        ref = reference_attention(q, k, v, cu)
        e = _errors(int8_attention(q, k, v, cu, n), ref)
        worst = min(worst, e["cos_worst_token"])
        assert e["mean_abs"] < 3e-3 and e["max_abs"] < 0.5, (f, e)
    assert worst > 0.997
