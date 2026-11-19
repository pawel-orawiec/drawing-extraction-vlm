from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

EXAMPLE_PATH = (
    Path(__file__).resolve().parent.parent / "benchmarks" / "examples" / "example-record.json"
)


@pytest.fixture
def example() -> dict[str, Any]:
    record: dict[str, Any] = json.loads(EXAMPLE_PATH.read_text())
    return copy.deepcopy(record)
