"""Loading and validating `drawing-extraction/v1` records."""

from __future__ import annotations

import json
from functools import cache
from importlib import resources
from typing import Any

from jsonschema import Draft202012Validator

from drawing_extraction.normalize import canonical_decimal, normalize_text, normalize_thread

SCHEMA_RESOURCE = "drawing-extraction-v1.schema.json"

Record = dict[str, Any]

TITLE_BLOCK_FIELDS = (
    "drawing_number",
    "title",
    "revision",
    "material",
    "scale",
    "units",
    "general_tolerance",
    "sheet",
    "date",
)
LIST_FIELDS = ("dimensions", "gdt", "datums", "surface_finish", "bom")


@cache
def load_schema() -> dict[str, Any]:
    text = resources.files("drawing_extraction.schemas").joinpath(SCHEMA_RESOURCE).read_text()
    schema: dict[str, Any] = json.loads(text)
    Draft202012Validator.check_schema(schema)
    return schema


@cache
def _validator() -> Draft202012Validator:
    return Draft202012Validator(load_schema())


def schema_errors(record: object) -> list[str]:
    """Return human-readable schema violations; empty when the record is valid."""
    errors = sorted(_validator().iter_errors(record), key=lambda e: list(e.absolute_path))
    return [f"/{'/'.join(str(p) for p in e.absolute_path)}: {e.message}" for e in errors]


def ground_truth_errors(record: object) -> list[str]:
    """Schema violations plus the stricter ground-truth rules.

    Ground truth must already be canonical: every decimal and text field must be
    unchanged by the evaluator's normalization, so the label states exactly the
    form the evaluator compares against.
    """
    errors = schema_errors(record)
    if errors or not isinstance(record, dict):
        return errors

    def check_decimal(path: str, value: str | None) -> None:
        if value is not None and canonical_decimal(value) != value:
            errors.append(f"{path}: decimal {value!r} is not canonical")

    def check_text(path: str, value: str | None) -> None:
        if value is not None and normalize_text(value) != value:
            errors.append(f"{path}: text {value!r} is not normalized")

    def check_thread(path: str, value: str | None) -> None:
        if value is not None and normalize_thread(value) != value:
            errors.append(f"{path}: thread designation {value!r} is not normalized")

    for name in TITLE_BLOCK_FIELDS:
        value = record["title_block"][name]
        if isinstance(value, str):
            check_text(f"/title_block/{name}", value)

    for i, dim in enumerate(record["dimensions"]):
        base = f"/dimensions/{i}"
        check_decimal(f"{base}/nominal", dim["nominal"])
        check_decimal(f"{base}/angle", dim["angle"])
        check_thread(f"{base}/thread_designation", dim["thread_designation"])
        tol = dim["tolerance"]
        if tol is not None:
            for key in ("value", "upper", "lower", "max", "min"):
                if key in tol:
                    check_decimal(f"{base}/tolerance/{key}", tol[key])
        if (dim["kind"] == "thread") != (dim["thread_designation"] is not None):
            errors.append(f"{base}: thread_designation must be set exactly when kind is 'thread'")
        if (dim["kind"] == "chamfer") != (dim["angle"] is not None):
            errors.append(f"{base}: angle must be set exactly when kind is 'chamfer'")

    for i, frame in enumerate(record["gdt"]):
        check_decimal(f"/gdt/{i}/tolerance", frame["tolerance"])
    for i, finish in enumerate(record["surface_finish"]):
        check_decimal(f"/surface_finish/{i}/value", finish["value"])
    for i, row in enumerate(record["bom"]):
        for key in ("item", "part_number", "description", "material"):
            check_text(f"/bom/{i}/{key}", row[key])
    return errors


def empty_record() -> Record:
    """A valid record with every field absent — the labelling starting point."""
    return {
        "schema_version": "drawing-extraction/v1",
        "title_block": dict.fromkeys(TITLE_BLOCK_FIELDS),
        "dimensions": [],
        "gdt": [],
        "datums": [],
        "surface_finish": [],
        "bom": [],
    }
