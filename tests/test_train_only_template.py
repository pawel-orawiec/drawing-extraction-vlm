"""Train-only template `iso_a3_t1` (spec P1.2r, candidate (a))."""

from __future__ import annotations

import random
from decimal import Decimal

import pytest

from drawing_extraction.synth.freeze import _produce
from drawing_extraction.synth.generate import (
    GenerationError,
    check_template,
    generate_sheet,
)
from drawing_extraction.synth.plate import ISO_VOCABULARY, sample_plate
from drawing_extraction.synth.templates import iso_a3_t1
from drawing_extraction.textlayer import check_pdf


@pytest.mark.parametrize("split", ["dev", "test"])
def test_refused_outside_train(split: str) -> None:
    with pytest.raises(GenerationError, match="train only"):
        check_template(split, "iso_a3_t1")


def test_sheets_pass_the_text_layer_gate_and_are_deterministic() -> None:
    for seed in range(1_000_000, 1_000_006):
        a = generate_sheet("iso_a3_t1", seed, png=False)
        assert check_pdf(a.record, a.pdf).ok, seed
        b = generate_sheet("iso_a3_t1", seed, png=False)
        assert a.record == b.record and a.pdf == b.pdf
    assert _produce("train", "iso_a3_t1", 1_000_000, (0,), None)


def test_restyle_changes_printing_never_values() -> None:
    for seed in range(20):
        plate = sample_plate(random.Random(seed), ISO_VOCABULARY)
        out = iso_a3_t1.restyle(plate, random.Random(seed + 1))
        for before, after in zip(plate.dimensions(), out.dimensions(), strict=True):
            assert Decimal(before.nominal) == Decimal(after.nominal)
            if before.tolerance and before.tolerance["type"] != "fit":
                for key, value in before.tolerance.items():
                    if key != "type":
                        assert Decimal(value) == Decimal(after.tolerance[key])  # type: ignore[index]
        for name in out.redacted:
            assert out.title_block[name] is None and plate.title_block[name] is not None


def test_conventions_occur() -> None:
    records = [
        generate_sheet("iso_a3_t1", s, png=False).record for s in range(1_000_000, 1_000_030)
    ]
    nominals = [d["nominal"] for r in records for d in r["dimensions"]]
    assert any(n.endswith(".00") for n in nominals)
    threads = [
        d["thread_designation"] for r in records for d in r["dimensions"] if d["kind"] == "thread"
    ]
    assert any(t and t.endswith("H") for t in threads)
    tolerances = [r["title_block"]["general_tolerance"] or "" for r in records]
    assert any(t.startswith("X. +/- ") for t in tolerances)
    assert any(r["title_block"]["drawing_number"] is None for r in records)
