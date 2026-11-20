"""Human spot-check tooling: sample, prepare, verify (spec P1.0e)."""

from __future__ import annotations

import collections
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from drawing_extraction.synth import spotcheck as sc
from drawing_extraction.synth.freeze import BENCHMARK_VERSION, Entry

LOCK = Path(__file__).resolve().parents[1] / "benchmarks" / "frozen" / "p1.0-synthetic-v1.lock.json"


def _complete_results(answer: str = "yes") -> dict[str, Any]:
    entries = sc.sample()
    return {
        "benchmark_version": BENCHMARK_VERSION,
        "lock_sha256": hashlib.sha256(LOCK.read_bytes()).hexdigest(),
        "sample_sha256": sc.sample_sha256(entries),
        "sheets": [
            {"sheet_id": e.sheet_id, "answers": dict.fromkeys(sc.ITEMS, answer), "note": ""}
            for e in entries
        ],
    }


def test_sample_matches_the_spec_table() -> None:
    entries = sc.sample()
    assert len(entries) == 30
    assert entries == sc.sample()  # fixed, not drawn per run
    assert len({e.cluster for e in entries}) == 30  # one sheet per drawing
    counts = collections.Counter((e.split, e.template, e.level) for e in entries)
    for split, template, quota in sc.QUOTAS:
        for level, n in enumerate(quota):
            assert counts[(split, template, level)] == n, (split, template, level)
    assert sum(sum(q) for _, _, q in sc.QUOTAS) == 30


def test_verify_accepts_a_complete_all_yes_file() -> None:
    results = _complete_results()
    assert sc.verify(LOCK, results) == []
    assert sc.summary(results) == {"sheets": 30, "passed": 30, "flagged": 0}


def test_verify_rejects_incomplete_or_unresolved_files() -> None:
    base = _complete_results()

    missing = copy.deepcopy(base)
    gone = missing["sheets"].pop()["sheet_id"]
    assert f"{gone}: missing" in sc.verify(LOCK, missing)

    extra = copy.deepcopy(base)
    extra["sheets"].append({**extra["sheets"][0], "sheet_id": "iso_a3_v1-0100099-d9"})
    assert any("not in the sample" in p for p in sc.verify(LOCK, extra))

    twice = copy.deepcopy(base)
    twice["sheets"].append(copy.deepcopy(twice["sheets"][0]))
    assert any("more than once" in p for p in sc.verify(LOCK, twice))

    unanswered = copy.deepcopy(base)
    del unanswered["sheets"][3]["answers"]["completeness"]
    assert any("completeness not answered" in p for p in sc.verify(LOCK, unanswered))

    flagged = copy.deepcopy(base)
    flagged["sheets"][5]["answers"]["values"] = "no"
    problems = sc.verify(LOCK, flagged)
    assert any("flagged without a note" in p for p in problems)
    assert any("unresolved" in p for p in problems)
    assert sc.summary(flagged)["flagged"] == 1

    flagged["sheets"][5]["note"] = "the 2.250 dimension is listed as 2.205"
    assert [p for p in sc.verify(LOCK, flagged) if "unresolved" in p]
    flagged["sheets"][5]["resolution"] = "not a label error: misread at fit zoom"
    assert sc.verify(LOCK, flagged) == []

    other_sample = copy.deepcopy(base)
    other_sample["sample_sha256"] = "0" * 64
    assert "results were made for a different sample" in sc.verify(LOCK, other_sample)


@pytest.fixture()
def two_sheet_sample(monkeypatch: pytest.MonkeyPatch) -> list[Entry]:
    full = sc.sample()
    small = [next(e for e in full if e.level == 0), next(e for e in full if e.level == 3)]
    monkeypatch.setattr(sc, "sample", lambda: small)
    return small


def test_prepare_writes_a_page_for_the_sample(
    tmp_path: Path, two_sheet_sample: list[Entry]
) -> None:
    assert sc.prepare(LOCK, tmp_path, jobs=1) == []
    page = (tmp_path / "review.html").read_text()
    assert sc.DATA_PLACEHOLDER not in page
    for e in two_sheet_sample:
        assert e.sheet_id in page
        assert (tmp_path / "sheets" / e.sheet_id / "sheet.png").is_file()


def test_prepare_fails_on_a_tampered_lock(tmp_path: Path, two_sheet_sample: list[Entry]) -> None:
    lock: dict[str, Any] = json.loads(LOCK.read_text())
    target = two_sheet_sample[1].sheet_id
    for sheet in lock["sheets"]:
        if sheet["sheet_id"] == target:
            sheet["sha256"]["png"] = "0" * 64
    tampered = tmp_path / "lock.json"
    tampered.write_text(json.dumps(lock))
    mismatches = sc.prepare(tampered, tmp_path / "out", jobs=1)
    assert len(mismatches) == 1 and mismatches[0].startswith(f"{target}: png")
    assert not (tmp_path / "out" / "review.html").exists()
