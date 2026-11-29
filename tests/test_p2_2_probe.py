"""Spec P2.2 probe helpers without a GPU: quantiles, the FP32 reference and the error measures."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

torch = pytest.importorskip("torch")


def _probe() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "p2_2_probe", Path(__file__).parents[1] / "scripts" / "p2_2_probe.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_quantiles_pick_ranked_values() -> None:
    q = _probe().quantiles([float(i) for i in range(1, 201)])
    assert q["n"] == 200 and q["p50"] == 101.0 and q["p99"] == 198.0 and q["max"] == 200.0


def test_chunked_reference_equals_softmax_attention() -> None:
    gen = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(2, 37, 8, generator=gen) for _ in range(3))
    scale = 8**-0.5
    want = torch.softmax(q @ k.transpose(1, 2) * scale, dim=-1) @ v
    got = _probe().reference_fp32(q, k, v, scale, chunk=10)
    assert torch.allclose(got, want, atol=1e-6)


def test_errors_against_reference() -> None:
    probe = _probe()
    ref = torch.ones(2, 4, 3)
    same = probe.errors(ref.clone(), ref)
    assert same["max_abs"] == 0 and same["cosine"] == pytest.approx(1.0)
    off = ref.clone()
    off[:, 1] = -1.0  # one token flipped in every head
    e = probe.errors(off, ref)
    assert e["max_abs"] == pytest.approx(2.0) and e["cosine_worst_token"] == pytest.approx(-1.0)
    assert e["cosine"] == pytest.approx(0.5)
