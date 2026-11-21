"""P1.2 training data: targets, disjoint seeds, contamination guard (spec p1-2-finetune)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from drawing_extraction.baseline.parse import parse_output
from drawing_extraction.cli import train_data_main
from drawing_extraction.schema import load_schema
from drawing_extraction.train.data import (
    DataConfig,
    DataError,
    build,
    contamination,
    seed_ranges,
    target_text,
)

LOCK = Path(__file__).resolve().parents[1] / "benchmarks/frozen/p1.0-synthetic-v1.lock.json"


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("train")
    argv = ["--output", str(root), "--lock", str(LOCK), "--drawings", "3", "--val-drawings", "1"]
    assert train_data_main([*argv, "--jobs", "2"]) == 0
    return root


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_dataset_layout_and_card(dataset: Path) -> None:
    card = json.loads((dataset / "dataset.json").read_text())
    train, val = _jsonl(dataset / "train.jsonl"), _jsonl(dataset / "val.jsonl")
    assert card["sheets"] == {"train": 6, "val": 2}
    assert card["seeds"] == {"train": [1_000_000, 1_000_003], "val": [1_000_003, 1_000_004]}
    assert card["source"] == "synthetic" and card["prompt"] == "extract-v3"
    assert card["contamination_guard"]["lock_benchmark_version"] == "p1.0-synthetic-v1"
    assert [e["degradation_level"] for e in train] == [0, 1, 0, 2, 0, 3]
    assert [e["degradation_level"] for e in val] == [0, 1]
    assert {e["cluster"] for e in train}.isdisjoint({e["cluster"] for e in val})
    for example in train + val:
        assert (dataset / example["image"]).is_file()


def test_target_is_the_record_and_parses_back(dataset: Path) -> None:
    import jsonschema

    schema = load_schema()
    for example in _jsonl(dataset / "train.jsonl"):
        record = json.loads((dataset / "records" / f"{example['sheet_id']}.json").read_text())
        assert example["target"] == target_text(record)
        parsed = parse_output(example["target"])
        assert parsed.error is None and parsed.record == record
        jsonschema.validate(record, schema)


def test_existing_dataset_is_never_overwritten(dataset: Path) -> None:
    with pytest.raises(DataError, match="already holds"):
        build(DataConfig(output=dataset, lock=LOCK, drawings=1, val_drawings=1))


def test_seed_ranges_are_disjoint_and_above_the_frozen_ranges() -> None:
    ranges = seed_ranges(DataConfig(output=Path("x"), lock=LOCK, drawings=1000))
    assert ranges["train"] == range(1_000_000, 1_001_000)
    assert ranges["val"] == range(1_001_000, 1_001_100)
    frozen = {s["seed"] for s in json.loads(LOCK.read_text())["sheets"]}
    assert max(frozen) < ranges["train"].start


def test_guard_catches_frozen_seeds_and_hashes() -> None:
    lock = {
        "sheets": [
            {"template": "iso_a3_v1", "seed": 100_000, "sha256": {"png": "aa", "record": "bb"}},
        ]
    }
    clean = {"seed": 1_000_000, "rows": [{"sheet_id": "x", "sha256": {"png": "cc"}}]}
    assert contamination(lock, [clean]) == []
    same_seed = {"seed": 100_000, "rows": []}
    same_hash = {"seed": 1_000_001, "rows": [{"sheet_id": "y", "sha256": {"record": "bb"}}]}
    problems = contamination(lock, [same_seed, same_hash])
    assert len(problems) == 2
    assert "frozen lock" in problems[0] and "hash equals" in problems[1]


def test_guard_failure_writes_no_examples(tmp_path: Path) -> None:
    lock = json.loads(LOCK.read_text())
    lock["sheets"].append({"template": "iso_a3_v1", "seed": 1_000_000, "sha256": {}})
    bad_lock = tmp_path / "lock.json"
    bad_lock.write_text(json.dumps(lock))
    out = tmp_path / "data"
    with pytest.raises(DataError, match="contamination"):
        build(DataConfig(output=out, lock=bad_lock, drawings=1, val_drawings=1))
    assert not (out / "train.jsonl").exists() and not (out / "dataset.json").exists()
