"""Spec P2.2 part A: the fused image-preparation kernel against the processor's arithmetic.

The oracle is torchvision itself (`tvF.resize` uint8 antialiased bicubic on
the CPU, `tvF.normalize`), not our mirror of it. GPU tests skip without CUDA.
"""

from __future__ import annotations

from typing import Any

import pytest

torch = pytest.importorskip("torch")
tvF = pytest.importorskip("torchvision.transforms.v2.functional")
from torchvision.transforms import InterpolationMode  # noqa: E402

from drawing_extraction.kernels import image_prep  # noqa: E402

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _mirror_pass(x: Any, out_size: int, dim: int) -> Any:
    """One resize pass with `resize_weights`, in int64 numpy-free torch."""
    firsts, ints, prec = image_prep.resize_weights(x.shape[dim], out_size)
    x = x.to(torch.int64).movedim(dim, -1)
    cols = []
    for lo, w in zip(firsts, ints, strict=True):
        acc = torch.full(x.shape[:-1], 1 << (prec - 1), dtype=torch.int64)
        for k, v in enumerate(w):
            acc += x[..., lo + k] * v
        cols.append((acc >> prec).clamp(0, 255))
    return torch.stack(cols, -1).movedim(-1, dim).to(torch.uint8)


def _mirror_resize(img: Any, h: int, w: int) -> Any:
    if w != img.shape[-1]:
        img = _mirror_pass(img, w, -1)
    if h != img.shape[-2]:
        img = _mirror_pass(img, h, -2)
    return img


@pytest.mark.parametrize(
    ("src", "dst"),
    [
        ((1810, 2560), (1824, 2560)),  # the dev case: vertical upscale only
        ((97, 131), (64, 96)),  # downscale both
        ((40, 33), (96, 64)),  # upscale both
        ((257, 300), (192, 512)),  # mixed
    ],
)
@pytest.mark.parametrize("channels", [1, 3])
def test_weight_mirror_is_bit_identical_to_torchvision(
    src: tuple[int, int], dst: tuple[int, int], channels: int
) -> None:
    g = torch.Generator().manual_seed(src[0] * 7 + channels)
    img = torch.randint(0, 256, (channels, *src), dtype=torch.uint8, generator=g)
    # sharp edges as on a drawing, so rounding and clamping are exercised
    img[:, ::7] = 0
    img[:, :, ::5] = 255
    ref = tvF.resize(img, list(dst), interpolation=InterpolationMode.BICUBIC, antialias=True)
    assert torch.equal(_mirror_resize(img, *dst), ref)


def test_norm_params_are_vllms() -> None:
    w, b = image_prep.norm_params()
    assert w.dtype == torch.float32 and torch.equal(w, torch.full((3,), 2 * (1 / 255)).float())
    assert torch.equal(b, torch.full((3,), -1.0))


def test_weights_sum_to_one_unit() -> None:
    firsts, ints, prec = image_prep.resize_weights(1810, 1824)
    assert prec == 14
    # each weight is rounded on its own, so a row may miss one unit by a few counts
    assert all(abs(sum(w) - (1 << prec)) <= len(w) for w in ints)
    assert len(firsts) == 1824 and max(len(w) for w in ints) <= 4


@pytest.mark.parametrize("hw", [(1810, 2560), (1656, 2560), (300, 200), (4000, 5000), (50, 60)])
def test_target_size_matches_the_processor(hw: tuple[int, int]) -> None:
    qwen = pytest.importorskip("transformers.models.qwen2_vl.image_processing_qwen2_vl")
    expected = qwen.smart_resize(*hw, factor=32, min_pixels=65_536, max_pixels=16_777_216)
    assert image_prep.target_size(*hw) == tuple(expected)


@gpu
@pytest.mark.parametrize(
    "hw",
    [(1810, 2560), (100, 150), (70, 61), (333, 129), (640, 448)],
)
@pytest.mark.parametrize("channels", [1, 3])
def test_kernel_is_bit_identical_to_the_processor_arithmetic(
    hw: tuple[int, int], channels: int
) -> None:
    g = torch.Generator().manual_seed(hw[0] + 31 * channels)
    img = torch.randint(0, 256, (channels, *hw), dtype=torch.uint8, generator=g)
    img[:, ::9] = 0
    img[:, :, 3::11] = 255
    ref, grid = image_prep.reference_pixels(img)
    src = img[0] if channels == 1 else img
    out, out_grid = image_prep.prepare_pixels(src.cuda())
    assert out_grid == grid
    assert out.dtype == torch.uint8
    assert torch.equal(out.cpu(), ref)
    for dtype in (torch.float32, torch.bfloat16):
        norm, _ = image_prep.prepare_pixels(src.cuda(), dtype=dtype)
        assert torch.equal(norm.cpu(), image_prep.normalize_reference(ref, dtype))


@gpu
def test_kernel_reads_strided_input() -> None:
    img = torch.randint(0, 256, (3, 130, 170), dtype=torch.uint8)
    ref, _ = image_prep.reference_pixels(img)
    hwc = img.permute(1, 2, 0).contiguous().cuda()  # (H, W, C) storage
    out, _ = image_prep.prepare_pixels(hwc.permute(2, 0, 1))
    assert torch.equal(out.cpu(), ref)


@gpu
def test_kernel_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        image_prep.prepare_pixels(torch.zeros((64, 64), dtype=torch.float32, device="cuda"))
    with pytest.raises(ValueError):
        image = torch.zeros((64, 64), dtype=torch.uint8, device="cuda")
        image_prep.prepare_pixels(image, dtype=torch.float16)
    with pytest.raises(ValueError):
        image_prep.prepare_pixels(torch.zeros((2, 64, 64), dtype=torch.uint8, device="cuda"))
    with pytest.raises(ValueError):
        image_prep.prepare_pixels(torch.zeros((64, 64), dtype=torch.uint8))
