from __future__ import annotations

from typing import Any

import pytest

from drawing_extraction.schema import empty_record, ground_truth_errors, load_schema, schema_errors


def test_schema_is_valid_draft_2020_12() -> None:
    load_schema()  # check_schema raises on an invalid schema


def test_empty_record_is_valid_ground_truth() -> None:
    assert ground_truth_errors(empty_record()) == []


def test_example_is_valid_ground_truth(example: dict[str, Any]) -> None:
    assert ground_truth_errors(example) == []


def test_missing_field_is_rejected(example: dict[str, Any]) -> None:
    del example["title_block"]["revision"]
    assert schema_errors(example)


def test_extra_field_is_rejected(example: dict[str, Any]) -> None:
    example["dimensions"][0]["confidence"] = 0.9
    assert schema_errors(example)


@pytest.mark.parametrize("designation", ["H7", "g6", "JS9", "H7/g6", "h11"])
def test_fit_designations_accepted(example: dict[str, Any], designation: str) -> None:
    example["dimensions"][2]["tolerance"]["designation"] = designation
    assert schema_errors(example) == []


@pytest.mark.parametrize("designation", ["H", "7", "H7/", "H7 g6", "H123"])
def test_bad_fit_designations_rejected(example: dict[str, Any], designation: str) -> None:
    example["dimensions"][2]["tolerance"]["designation"] = designation
    assert schema_errors(example)


def test_prediction_may_use_decimal_comma_but_ground_truth_may_not(
    example: dict[str, Any],
) -> None:
    example["dimensions"][1]["tolerance"]["value"] = "0,1"
    assert schema_errors(example) == []
    assert any("not canonical" in e for e in ground_truth_errors(example))


def test_ground_truth_thread_consistency(example: dict[str, Any]) -> None:
    example["dimensions"][7]["thread_designation"] = None
    assert any("thread_designation" in e for e in ground_truth_errors(example))


def test_ground_truth_chamfer_angle_consistency(example: dict[str, Any]) -> None:
    example["dimensions"][0]["angle"] = "45"
    assert any("angle" in e for e in ground_truth_errors(example))


def test_ground_truth_text_must_be_normalized(example: dict[str, Any]) -> None:
    example["title_block"]["title"] = "Drive  shaft "
    assert any("not normalized" in e for e in ground_truth_errors(example))


def test_date_must_be_iso(example: dict[str, Any]) -> None:
    example["title_block"]["date"] = "19.11.2026"
    assert schema_errors(example)
