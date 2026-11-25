"""Frozen synthetic `dev` / `test` splits (spec P1.0d) and the selection set (spec P1.2a).

`plan()` is the composition as data; `drawing-freeze` generates every sheet and
writes the lock (hashes); `drawing-build-benchmark` regenerates one split and
checks every hash against the lock.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from drawing_extraction import SCHEMA_VERSION
from drawing_extraction.synth import GENERATOR_VERSION
from drawing_extraction.synth.fonts import font_hashes
from drawing_extraction.synth.generate import (
    check_seed,
    check_template,
    degrade_sheet,
    generate_sheet,
    library_versions,
    manifest_row,
    sheet_id,
    write_sheet,
)
from drawing_extraction.textlayer import check_pdf

BENCHMARK_VERSION = "p1.0-synthetic-v1"
# split -> (template, first seed, drawings). Each drawing: level 0 + level 1 + i mod 3.
COMPOSITION: dict[str, tuple[tuple[str, int, int], ...]] = {
    "dev": (("iso_a3_v1", 100_000, 100),),
    "test": (
        ("iso_a3_v1", 300_000, 120),
        ("iso_a3_h1", 300_000, 60),
        ("asme_b_h1", 300_000, 60),
    ),
}
LEVEL_RULE = "drawing i of a template: level 0 and level 1 + i mod 3"

Composition = dict[str, tuple[tuple[str, int, int], ...]]

# Selection set (spec P1.2a): a `selection` template, `dev` split only, used to
# choose between runs without touching the `test` held-out templates.
SELECTION_VERSION = "p1.2-select-v1"
SELECTION: Composition = {"dev": (("iso_a3_s1", 150_000, 100),)}
SET_VERSIONS = (BENCHMARK_VERSION, SELECTION_VERSION)
LOCK_FILES = {
    BENCHMARK_VERSION: "benchmarks/frozen/p1.0-synthetic-v1.lock.json",
    SELECTION_VERSION: "benchmarks/frozen/p1.2-select-v1.lock.json",
}


class FreezeError(RuntimeError):
    pass


@dataclass(frozen=True)
class Entry:
    sheet_id: str
    split: str
    template: str
    seed: int
    level: int
    cluster: str


def composition_of(version: str) -> Composition:
    """The composition of a named set, looked up at call time."""
    if version == BENCHMARK_VERSION:
        return COMPOSITION
    if version == SELECTION_VERSION:
        return SELECTION
    raise FreezeError(f"unknown benchmark set {version!r}; expected one of {list(SET_VERSIONS)}")


def plan(composition: Composition | None = None) -> list[Entry]:
    entries = []
    for split, parts in (COMPOSITION if composition is None else composition).items():
        for template, first, drawings in parts:
            for i in range(drawings):
                seed = first + i
                base = sheet_id(template, seed)
                level = 1 + i % 3
                entries.append(Entry(base, split, template, seed, 0, base))
                entries.append(Entry(f"{base}-d{level}", split, template, seed, level, base))
    return entries


def _drawings(entries: list[Entry]) -> Iterator[tuple[str, str, int, tuple[int, ...]]]:
    """(split, template, seed, levels) per drawing, in plan order."""
    grouped: dict[tuple[str, str, int], list[int]] = {}
    for e in entries:
        grouped.setdefault((e.split, e.template, e.seed), []).append(e.level)
    for (split, template, seed), levels in grouped.items():
        yield split, template, seed, tuple(levels)


def _produce(
    split: str, template: str, seed: int, levels: tuple[int, ...], output: str | None
) -> list[dict[str, Any]]:
    """Generate one drawing at its levels; gate the text layer; optionally write it."""
    check_template(split, template)
    check_seed(split, seed)
    clean = generate_sheet(template, seed)
    report = check_pdf(clean.record, clean.pdf)
    if not report.ok:
        raise FreezeError(f"{clean.sheet_id}: text-layer check failed: {report.errors()[:3]}")
    rows = []
    for level in levels:
        sheet = degrade_sheet(clean, level)
        if output is not None:
            write_sheet(Path(output), sheet)
        hashes = {k: sheet.meta["sha256"][k] for k in ("record", "pdf", "png")}
        rows.append(
            {
                "sheet_id": sheet.sheet_id,
                "sha256": hashes,
                "manifest": {**manifest_row(sheet, split), "cluster": clean.sheet_id},
            }
        )
    return rows


def regenerate(entries: list[Entry], output: Path | None, jobs: int) -> dict[str, dict[str, Any]]:
    drawings = list(_drawings(entries))
    target = str(output) if output is not None else None
    if jobs <= 1:
        return {row["sheet_id"]: row for d in drawings for row in _produce(*d, target)}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(_produce, *d, target) for d in drawings]
        return {row["sheet_id"]: row for f in futures for row in f.result()}


def freeze(jobs: int, version: str = BENCHMARK_VERSION) -> dict[str, Any]:
    composition = composition_of(version)
    entries = plan(composition)
    produced = regenerate(entries, None, jobs)
    how = f"uv run drawing-freeze --output {LOCK_FILES[version]}"
    if version != BENCHMARK_VERSION:
        how += f" --set {version}"
    return {
        "benchmark_version": version,
        "generator_version": GENERATOR_VERSION,
        "schema_version": SCHEMA_VERSION,
        "how": how,
        "composition": {
            split: [{"template": t, "first_seed": s, "drawings": n} for t, s, n in parts]
            for split, parts in composition.items()
        },
        "level_rule": LEVEL_RULE,
        "libraries": library_versions(),
        "fonts": font_hashes(),
        "sheets": [{**asdict(e), "sha256": produced[e.sheet_id]["sha256"]} for e in entries],
    }


def lock_bytes(lock: dict[str, Any]) -> bytes:
    return (json.dumps(lock, indent=1, ensure_ascii=False) + "\n").encode()


def check_lock(lock: dict[str, Any], version: str = BENCHMARK_VERSION) -> list[str]:
    """Problems that make a lock unusable with this code, without regenerating."""
    problems = []
    if lock.get("benchmark_version") != version or version not in SET_VERSIONS:
        problems.append(f"lock is {lock.get('benchmark_version')!r}, code is {version}")
        return problems
    if lock.get("generator_version") != GENERATOR_VERSION:
        problems.append(
            f"lock was made by generator {lock.get('generator_version')}, "
            f"this is {GENERATOR_VERSION}: build a new benchmark version"
        )
    listed = [{k: v for k, v in s.items() if k != "sha256"} for s in lock.get("sheets", [])]
    if listed != [asdict(e) for e in plan(composition_of(version))]:
        problems.append("lock entries differ from the composition in code")
    return problems


def hash_mismatches(
    lock: dict[str, Any], entries: list[Entry], produced: dict[str, dict[str, Any]]
) -> list[str]:
    expected = {s["sheet_id"]: s["sha256"] for s in lock["sheets"]}
    return [
        f"{e.sheet_id}: {kind} {produced[e.sheet_id]['sha256'][kind]} != lock {want}"
        for e in entries
        for kind, want in expected[e.sheet_id].items()
        if produced[e.sheet_id]["sha256"][kind] != want
    ]


def build(
    lock_path: Path,
    split: str,
    output: Path,
    jobs: int,
    provenance: dict[str, Any] | None = None,
) -> list[str]:
    """Regenerate `split` into `output`; returns hash mismatches (empty = success).

    `manifest.jsonl` is written only when every hash matches, so a failed build
    never yields a loadable benchmark root.
    """
    raw = lock_path.read_bytes()
    lock = json.loads(raw)
    version = str(lock.get("benchmark_version"))
    problems = check_lock(lock, version)
    if problems:
        raise FreezeError("; ".join(problems))
    entries = [e for e in plan(composition_of(version)) if e.split == split]
    if not entries:
        raise FreezeError(f"lock has no {split!r} sheets")
    output.mkdir(parents=True, exist_ok=True)
    produced = regenerate(entries, output, jobs)
    mismatches = hash_mismatches(lock, entries, produced)
    if mismatches:
        return mismatches
    info = {
        "benchmark_version": lock["benchmark_version"],
        "split": split,
        "schema_version": SCHEMA_VERSION,
        "generator_version": GENERATOR_VERSION,
        "lock_sha256": hashlib.sha256(raw).hexdigest(),
        "libraries": library_versions(),
        "fonts": font_hashes(),
        **(provenance or {}),
    }
    (output / "benchmark.json").write_text(json.dumps(info, indent=2) + "\n")
    with (output / "manifest.jsonl").open("w") as manifest:
        for e in entries:
            manifest.write(json.dumps(produced[e.sheet_id]["manifest"]) + "\n")
    return []
