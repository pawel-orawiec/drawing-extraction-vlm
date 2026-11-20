"""Human spot-check of the frozen synthetic benchmark (spec P1.0e).

`sample()` fixes the 30 sheets in code; `prepare` regenerates them (hashes
checked against the lock) and writes an offline review page; `verify` checks
a results file downloaded from that page.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any

from drawing_extraction.synth.freeze import (
    BENCHMARK_VERSION,
    Entry,
    FreezeError,
    check_lock,
    hash_mismatches,
    plan,
    regenerate,
)

SAMPLE_KEY = f"{BENCHMARK_VERSION}:spot-check"
# (split, template, sheets at levels 0, 1, 2, 3)
QUOTAS: tuple[tuple[str, str, tuple[int, int, int, int]], ...] = (
    ("dev", "iso_a3_v1", (2, 1, 1, 0)),
    ("test", "iso_a3_v1", (2, 1, 1, 2)),
    ("test", "iso_a3_h1", (4, 2, 2, 2)),
    ("test", "asme_b_h1", (4, 2, 2, 2)),
)
ITEMS: dict[str, str] = {
    "values": "Every listed label is printed on the sheet as listed (value, tolerance, fit, "
    "Nx count). For limits only max and min are printed; the listed nominal is the basic size.",
    "association": "Each dimension has the right kind (linear, ⌀, R, chamfer, thread); each "
    "GD&T frame, datum and surface symbol has the right characteristic, zone, modifier and "
    "datum order.",
    "completeness": "Everything printed that the labels cover (dimensions, tolerances, fits, "
    "GD&T frames, datum symbols, surface symbols, title block, parts list) is in the labels. "
    "Nothing is missing.",
    "title_block": "Listed title-block and parts-list fields match the sheet; fields listed "
    "as absent are blank on the sheet.",
    "readability": "A person can read every listed value on this image.",
    "artefacts": "No stamp, fold line, specks or noise hides or changes a listed value.",
}
ANSWERS = ("yes", "no", "unsure")
PAGE_TEMPLATE = Path(__file__).with_name("spot_check.html")
DATA_PLACEHOLDER = "/*SPOT_CHECK_DATA*/null"


def sample() -> list[Entry]:
    """The 30 sampled sheets, at most one per drawing, in review order."""
    digest = hashlib.sha256(SAMPLE_KEY.encode()).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    entries = plan()
    chosen: list[Entry] = []
    for split, template, quota in QUOTAS:
        pool = [e for e in entries if e.split == split and e.template == template]
        used: set[str] = set()
        # Degraded levels first (one per drawing), then clean sheets of unused drawings.
        for level in (1, 2, 3, 0):
            candidates = [e for e in pool if e.level == level and e.cluster not in used]
            picked = rng.sample(candidates, quota[level])
            used.update(e.cluster for e in picked)
            chosen.extend(picked)
    rng.shuffle(chosen)
    return chosen


def sample_sha256(entries: list[Entry]) -> str:
    return hashlib.sha256(json.dumps([e.sheet_id for e in entries]).encode()).hexdigest()


def _load_lock(lock_path: Path) -> tuple[dict[str, Any], str]:
    raw = lock_path.read_bytes()
    lock = json.loads(raw)
    problems = check_lock(lock)
    if problems:
        raise FreezeError("; ".join(problems))
    return lock, hashlib.sha256(raw).hexdigest()


def prepare(lock_path: Path, output: Path, jobs: int) -> list[str]:
    """Regenerate the sample into `output` and write `review.html`; returns hash mismatches."""
    lock, lock_sha = _load_lock(lock_path)
    entries = sample()
    output.mkdir(parents=True, exist_ok=True)
    produced = regenerate(entries, output, jobs)
    mismatches = hash_mismatches(lock, entries, produced)
    if mismatches:
        return mismatches
    sheets = []
    for e in entries:
        meta = json.loads((output / "sheets" / e.sheet_id / "meta.json").read_text())
        sheets.append(
            {
                **asdict(e),
                "image": f"sheets/{e.sheet_id}/sheet.png",
                "record": json.loads((output / "records" / f"{e.sheet_id}.json").read_text()),
                "degradation": meta.get("degradation"),
            }
        )
    data = {
        "benchmark_version": BENCHMARK_VERSION,
        "lock_sha256": lock_sha,
        "sample_sha256": sample_sha256(entries),
        "items": ITEMS,
        "answers": ANSWERS,
        "sheets": sheets,
    }
    embedded = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    page = PAGE_TEMPLATE.read_text()
    if DATA_PLACEHOLDER not in page:
        raise FreezeError(f"{PAGE_TEMPLATE} has no data placeholder")
    (output / "review.html").write_text(page.replace(DATA_PLACEHOLDER, embedded))
    return []


def verify(lock_path: Path, results: dict[str, Any]) -> list[str]:
    """Problems with a results file; empty means complete with nothing unresolved."""
    _, lock_sha = _load_lock(lock_path)
    entries = sample()
    problems = []
    if results.get("benchmark_version") != BENCHMARK_VERSION:
        problems.append(f"results are for {results.get('benchmark_version')!r}")
    if results.get("lock_sha256") != lock_sha:
        problems.append("results were made from a different lock file")
    if results.get("sample_sha256") != sample_sha256(entries):
        problems.append("results were made for a different sample")
    rows = results.get("sheets", [])
    ids = [row.get("sheet_id") for row in rows]
    expected = [e.sheet_id for e in entries]
    for sid in sorted({i for i in ids if ids.count(i) > 1}, key=str):
        problems.append(f"{sid}: listed more than once")
    for sid in expected:
        if sid not in ids:
            problems.append(f"{sid}: missing")
    for sid in ids:
        if sid not in expected:
            problems.append(f"{sid}: not in the sample")
    for row in rows:
        if row.get("sheet_id") not in expected:
            continue
        sid, answers = row["sheet_id"], row.get("answers", {})
        flagged = []
        for item in ITEMS:
            answer = answers.get(item)
            if answer not in ANSWERS:
                problems.append(f"{sid}: {item} not answered")
            elif answer != "yes":
                flagged.append(item)
        if flagged and not str(row.get("note", "")).strip():
            problems.append(f"{sid}: {', '.join(flagged)} flagged without a note")
        if flagged and not str(row.get("resolution", "")).strip():
            problems.append(f"{sid}: {', '.join(flagged)} unresolved")
    return problems


def summary(results: dict[str, Any]) -> dict[str, int]:
    rows = results.get("sheets", [])
    answers = [r.get("answers", {}) for r in rows]
    passed = sum(all(a.get(i) == "yes" for i in ITEMS) for a in answers)
    flagged = sum(any(a.get(i) in ("no", "unsure") for i in ITEMS) for a in answers)
    return {"sheets": len(rows), "passed": passed, "flagged": flagged}
