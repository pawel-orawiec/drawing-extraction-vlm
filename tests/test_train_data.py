"""P1.2 training data: targets, disjoint seeds, contamination guard (spec p1-2-finetune)."""

from __future__ import annotations

import itertools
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


# ---------------------------------------------------------------- LoRA helpers (no GPU)


def test_lr_schedule_warms_up_then_decays_to_zero() -> None:
    from drawing_extraction.train.lora import lr_at

    lrs = [lr_at(s, 100, 1e-4, 0.03) for s in range(100)]
    assert lrs[0] == pytest.approx(1e-4 / 3) and lrs[2] == pytest.approx(1e-4)
    assert all(a >= b for a, b in itertools.pairwise(lrs[2:]))
    assert lrs[-1] < 1e-6


def test_answer_labels_mask_the_prompt_and_need_a_prefix() -> None:
    from drawing_extraction.train.lora import IGNORE, TrainError, answer_labels

    assert answer_labels([1, 2, 3, 4, 5], [1, 2, 3]) == [IGNORE, IGNORE, IGNORE, 4, 5]
    with pytest.raises(TrainError, match="prefix"):
        answer_labels([1, 9, 3, 4], [1, 2, 3])
    with pytest.raises(TrainError, match="no answer"):
        answer_labels([1, 2, 3], [1, 2, 3])


def test_lora_targets_language_layers_and_optionally_vision() -> None:
    import re

    from drawing_extraction.train.lora import target_modules

    lm = "model.language_model.layers.3."
    language = [lm + "self_attn.q_proj", lm + "linear_attn.in_proj_qkv", lm + "mlp.down_proj"]
    skipped = [lm + "linear_attn.in_proj_a", lm + "linear_attn.in_proj_b", "lm_head"]
    vision = ["model.visual.blocks.7.attn.qkv", "model.visual.blocks.7.mlp.linear_fc2"]
    text_only, with_vision = target_modules(False), target_modules(True)
    assert all(re.fullmatch(text_only, n) for n in language)
    assert not any(re.fullmatch(text_only, n) for n in skipped + vision)
    assert all(re.fullmatch(with_vision, n) for n in language + vision)
    assert not any(re.fullmatch(with_vision, n) for n in skipped)


def test_answer_span_requires_one_block_at_the_end() -> None:
    from drawing_extraction.train.lora import IGNORE, TrainError, answer_span

    assert answer_span([IGNORE, IGNORE, 7, 8, 9]) == 3
    with pytest.raises(TrainError):
        answer_span([IGNORE, 7, IGNORE, 8])
    with pytest.raises(TrainError):
        answer_span([IGNORE, IGNORE])


def test_answer_loss_equals_full_logits_loss() -> None:
    torch = pytest.importorskip("torch")
    from drawing_extraction.train.lora import IGNORE, answer_loss

    torch.manual_seed(0)
    full_logits = torch.randn(1, 10, 13)
    ids = torch.randint(0, 13, (1, 10))
    labels = ids.clone()
    labels[0, :6] = IGNORE

    class Out:
        def __init__(self, logits: Any) -> None:
            self.logits = logits

    def model(input_ids: Any, logits_to_keep: int) -> Out:
        return Out(full_logits[:, -logits_to_keep:, :])

    expected = torch.nn.functional.cross_entropy(
        full_logits[0, :-1], labels[0, 1:], ignore_index=IGNORE
    )
    got = answer_loss(model, {"input_ids": ids, "labels": labels})
    assert torch.allclose(got, expected)


# ---------------------------------------------------------------- train-only template (P1.2r)


def test_extra_template_goes_to_train_only(tmp_path: Path) -> None:
    out = tmp_path / "mixed"
    card = build(
        DataConfig(
            output=out,
            lock=LOCK,
            drawings=1,
            val_drawings=1,
            extra_template="iso_a3_t1",
            extra_drawings=2,
        )
    )
    train = _jsonl(out / "train.jsonl")
    val = _jsonl(out / "val.jsonl")
    assert sum(r["sheet_id"].startswith("iso_a3_t1-") for r in train) == 4
    assert sum(r["sheet_id"].startswith("iso_a3_v1-") for r in train) == 2
    assert all(r["sheet_id"].startswith("iso_a3_v1-") for r in val)
    assert card["extra_template"]["seeds"] == [1_000_000, 1_000_002]
    with pytest.raises(DataError, match="extra"):
        build(DataConfig(output=tmp_path / "bad", lock=LOCK, drawings=1, extra_template="x"))
