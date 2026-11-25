"""Frozen splits: composition, lock, rebuild and tamper detection (spec P1.0d)."""

from __future__ import annotations

import collections
import json
from pathlib import Path
from typing import Any

import pytest

from drawing_extraction.evaluate import load_benchmark
from drawing_extraction.synth import GENERATOR_VERSION
from drawing_extraction.synth import freeze as fz
from drawing_extraction.synth.generate import TEMPLATES, degrade_sheet, generate_sheet

LOCK = Path(__file__).resolve().parents[1] / "benchmarks" / "frozen" / "p1.0-synthetic-v1.lock.json"


@pytest.fixture(scope="module")
def lock() -> dict[str, Any]:
    result: dict[str, Any] = json.loads(LOCK.read_text())
    return result


def test_composition_meets_the_benchmark_contract() -> None:
    entries = fz.plan()
    by_split = collections.Counter(e.split for e in entries)
    assert by_split == {"dev": 200, "test": 480}
    assert len({e.sheet_id for e in entries}) == len(entries)
    test = [e for e in entries if e.split == "test"]
    held_out = [e for e in test if TEMPLATES[e.template].TEMPLATE_GROUP == "held_out"]
    assert len(held_out) / len(test) == 0.5  # contract: >= 25 %
    assert all(e.split == "test" for e in entries if e in held_out)
    assert all(TEMPLATES[e.template].TEMPLATE_GROUP == "seen" for e in entries if e.split == "dev")
    # Every drawing: exactly one clean sheet and one degraded twin, sharing a cluster.
    clusters = collections.defaultdict(list)
    for e in entries:
        clusters[e.cluster].append(e)
    for cluster, members in clusters.items():
        assert sorted(m.level for m in members)[0] == 0 and len(members) == 2, cluster
        assert members[0].sheet_id == cluster
    # Degraded levels balanced within each (split, template).
    for split, template in {(e.split, e.template) for e in entries}:
        levels = collections.Counter(
            e.level for e in entries if (e.split, e.template) == (split, template) and e.level
        )
        assert set(levels) == {1, 2, 3} and max(levels.values()) - min(levels.values()) <= 1


def test_test_drawings_are_fresh() -> None:
    """Generator development used test seeds 200000-200099; frozen test seeds avoid them."""
    assert all(e.seed >= 300_000 for e in fz.plan() if e.split == "test")


def test_committed_lock_matches_the_code(lock: dict[str, Any]) -> None:
    assert fz.check_lock(lock) == []


@pytest.mark.parametrize("template", ["iso_a3_v1", "iso_a3_h1", "asme_b_h1"])
def test_lock_spot_check_regenerates(lock: dict[str, Any], template: str) -> None:
    entry = next(s for s in lock["sheets"] if s["template"] == template and s["level"] == 3)
    sheet = degrade_sheet(generate_sheet(template, entry["seed"]), entry["level"])
    assert sheet.sheet_id == entry["sheet_id"]
    assert {k: sheet.meta["sha256"][k] for k in entry["sha256"]} == entry["sha256"]


@pytest.fixture
def tiny(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fz, "COMPOSITION", {"dev": (("iso_a3_v1", 100_000, 2),)})


def _write_lock(path: Path) -> None:
    path.write_bytes(fz.lock_bytes(fz.freeze(jobs=1)))


@pytest.mark.usefixtures("tiny")
def test_build_matches_lock_and_loads(tmp_path: Path) -> None:
    lock_path = tmp_path / "lock.json"
    _write_lock(lock_path)
    root = tmp_path / "dev"
    assert fz.build(lock_path, "dev", root, jobs=1) == []
    benchmark = load_benchmark(root)
    assert [s.sheet_id for s in benchmark.sheets] == [
        "iso_a3_v1-0100000",
        "iso_a3_v1-0100000-d1",
        "iso_a3_v1-0100001",
        "iso_a3_v1-0100001-d2",
    ]
    assert benchmark.sheets[1].meta["cluster"] == "iso_a3_v1-0100000"
    info = json.loads((root / "benchmark.json").read_text())
    assert info["benchmark_version"] == fz.BENCHMARK_VERSION and info["split"] == "dev"


@pytest.mark.usefixtures("tiny")
def test_tampered_lock_fails_without_a_manifest(tmp_path: Path) -> None:
    lock_path = tmp_path / "lock.json"
    _write_lock(lock_path)
    lock = json.loads(lock_path.read_text())
    lock["sheets"][1]["sha256"]["png"] = "0" * 64
    lock_path.write_bytes(fz.lock_bytes(lock))
    root = tmp_path / "dev"
    mismatches = fz.build(lock_path, "dev", root, jobs=1)
    assert len(mismatches) == 1 and "iso_a3_v1-0100000-d1: png" in mismatches[0]
    assert not (root / "manifest.jsonl").exists()


@pytest.mark.usefixtures("tiny")
def test_lock_from_another_generator_is_refused(tmp_path: Path) -> None:
    lock_path = tmp_path / "lock.json"
    _write_lock(lock_path)
    lock = json.loads(lock_path.read_text())
    lock["generator_version"] = "0.0.1"
    lock_path.write_bytes(fz.lock_bytes(lock))
    with pytest.raises(fz.FreezeError, match="generator"):
        fz.build(lock_path, "dev", tmp_path / "dev", jobs=1)
    with pytest.raises(fz.FreezeError, match="no 'test' sheets"):
        lock["generator_version"] = GENERATOR_VERSION
        lock_path.write_bytes(fz.lock_bytes(lock))
        fz.build(lock_path, "test", tmp_path / "t", jobs=1)


def test_selection_set_is_dev_only_and_disjoint_from_frozen_dev() -> None:
    """Spec P1.2a: one selection template, dev seeds, no overlap with p1.0 dev."""
    entries = fz.plan(fz.composition_of(fz.SELECTION_VERSION))
    assert len(entries) == 200 and {e.split for e in entries} == {"dev"}
    assert {TEMPLATES[e.template].TEMPLATE_GROUP for e in entries} == {"selection"}
    frozen = {(e.template, e.seed) for e in fz.plan()}
    assert not frozen & {(e.template, e.seed) for e in entries}
    assert all(150_000 <= e.seed < 150_100 for e in entries)
    templates = {e.template for e in fz.plan()}
    assert not templates & {e.template for e in entries}


def test_unknown_set_is_refused() -> None:
    with pytest.raises(fz.FreezeError, match="unknown benchmark set"):
        fz.freeze(jobs=1, version="nope")


def test_selection_lock_builds_and_is_not_a_p1_0_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(fz, "SELECTION", {"dev": (("iso_a3_s1", 150_000, 2),)})
    lock_path = tmp_path / "select.lock.json"
    lock_path.write_bytes(fz.lock_bytes(fz.freeze(jobs=1, version=fz.SELECTION_VERSION)))
    lock = json.loads(lock_path.read_text())
    assert lock["how"].endswith(f"--set {fz.SELECTION_VERSION}")
    assert fz.check_lock(lock) != []  # not accepted where a p1.0 lock is expected
    assert fz.check_lock(lock, fz.SELECTION_VERSION) == []
    root = tmp_path / "select"
    assert fz.build(lock_path, "dev", root, jobs=1) == []
    benchmark = load_benchmark(root)
    assert [s.meta["template_group"] for s in benchmark.sheets] == ["selection"] * 4
    info = json.loads((root / "benchmark.json").read_text())
    assert info["benchmark_version"] == fz.SELECTION_VERSION
    with pytest.raises(fz.FreezeError):
        fz.build(lock_path, "test", tmp_path / "none", jobs=1)
