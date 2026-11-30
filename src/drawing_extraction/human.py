"""Human-drafted slice from openly licensed drawings (spec P1.0f).

The source is one pinned PDF (Zenodo 10.5281/zenodo.24167336, CC BY 4.0). It is
fetched and hash-checked, never committed. Screening (one committed line per
page) and a seeded shuffle fix which pages enter `dev` and `test`; the lock pins
the rendered PNG and, once labelled, the record of every sheet.
"""

from __future__ import annotations

import hashlib
import io
import json
import random
import urllib.request
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pypdfium2 as pdfium

from drawing_extraction import SCHEMA_VERSION
from drawing_extraction.synth.generate import REFERENCE_DPI, library_versions

HUMAN_VERSION = "p1.0-human-v1"
SOURCE: dict[str, Any] = {
    "doi": "10.5281/zenodo.24167336",
    "record": "https://zenodo.org/records/24167336",
    "version": "V1.0",
    "published": "2026-11-12",
    "file": "1- 100 2D orthographic drawings.pdf",
    "url": "https://zenodo.org/records/24167336/files/1-%20100%202D%20orthographic%20drawings.pdf?download=1",
    "bytes": 35_513_665,
    "sha256": "aede14d63e4831b547f4e2180e231c766beec3796051d14100d83e648edc02d6",
    "pages": 100,
    "licence": "CC-BY-4.0",
}
SPLIT_KEY = f"{HUMAN_VERSION}:split"
OWNER_CHECK_KEY = f"{HUMAN_VERSION}:owner-check"
SPLIT_SIZES = {"dev": 20, "test": 60}
MIN_TEST = 50
# Owner sample check (spec P1.0f, labelling step 8): per round, this many
# raster-only sheets and this many sheets with a text layer.
OWNER_CHECK_PER_KIND = 5
# A page "has a text layer" when pdfium extracts at least this many characters.
TEXT_LAYER_MIN_CHARS = 20
SCREENING_RULES = {
    1: "personal data visible",
    2: "more than one part dimensioned",
    3: "a covered value is unreadable on the reference raster",
    4: "nothing the schema can score",
}
DATA_DIR = Path("benchmarks/human") / HUMAN_VERSION
LOCK_FILE = Path("benchmarks/frozen") / f"{HUMAN_VERSION}.lock.json"
DEFAULT_SOURCE_PATH = Path("build/sources/zenodo-24167336.pdf")


class HumanSliceError(RuntimeError):
    pass


@dataclass(frozen=True)
class Screening:
    page: int
    status: str  # "eligible" | "excluded"
    rule: int | None = None
    reason: str = ""


@dataclass(frozen=True)
class Drop:
    """A `dev`/`test` page found unlabellable after the split (spec P1.0f, rule 3 late)."""

    page: int
    reason: str


def sheet_id(page: int) -> str:
    return f"human-zenodo24167336-p{page:03d}"


def _rng(key: str) -> random.Random:
    return random.Random(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big"))


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --- screening and split -----------------------------------------------------


def parse_screening(lines: Iterable[str], pages: int = SOURCE["pages"]) -> list[Screening]:
    rows: list[Screening] = []
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        raw = json.loads(line)
        extra = set(raw) - {"page", "status", "rule", "reason"}
        if extra:
            raise HumanSliceError(f"screening line {n}: unknown keys {sorted(extra)}")
        rows.append(
            Screening(int(raw["page"]), raw["status"], raw.get("rule"), raw.get("reason", ""))
        )
    problems = []
    seen = [r.page for r in rows]
    if seen != list(range(1, pages + 1)):
        problems.append(f"screening must list pages 1..{pages} once, in order")
    for r in rows:
        if r.status == "eligible":
            if r.rule is not None:
                problems.append(f"page {r.page}: eligible page with a rule")
        elif r.status == "excluded":
            if r.rule not in SCREENING_RULES:
                problems.append(f"page {r.page}: excluded without a rule 1-4")
            if not r.reason.strip():
                problems.append(f"page {r.page}: excluded without a reason")
        else:
            problems.append(f"page {r.page}: status {r.status!r}")
    if problems:
        raise HumanSliceError("; ".join(problems[:10]))
    return rows


def parse_drops(lines: Iterable[str]) -> list[Drop]:
    drops = []
    for line in lines:
        if line.strip():
            raw = json.loads(line)
            if not str(raw.get("reason", "")).strip():
                raise HumanSliceError(f"drop of page {raw.get('page')} has no reason")
            drops.append(Drop(int(raw["page"]), str(raw["reason"])))
    return drops


def shuffled(eligible: Sequence[int]) -> list[int]:
    order = sorted(eligible)
    _rng(SPLIT_KEY).shuffle(order)
    return order


def assign(eligible: Sequence[int], drops: Sequence[Drop] = ()) -> dict[str, list[int]]:
    """`dev`, `test` and `reserve` pages; each drop is replaced by the next reserve page."""
    order = shuffled(eligible)
    first = SPLIT_SIZES["dev"]
    splits = {
        "dev": order[:first],
        "test": order[first : first + SPLIT_SIZES["test"]],
        "reserve": order[first + SPLIT_SIZES["test"] :],
    }
    for drop in drops:
        home = next((s for s in ("dev", "test") if drop.page in splits[s]), None)
        if home is None:
            raise HumanSliceError(f"dropped page {drop.page} is not in dev or test")
        splits[home].remove(drop.page)
        if splits["reserve"]:
            splits[home].append(splits["reserve"].pop(0))
    if len(splits["test"]) < MIN_TEST:
        raise HumanSliceError(
            f"test has {len(splits['test'])} sheets (< {MIN_TEST}) and the reserve is "
            "empty: stop and ask the owner (spec P1.0f)"
        )
    return splits


def owner_check_sample(sheets: Mapping[int, bool]) -> dict[str, list[int]]:
    """Seeded owner sample check: a first round and the extension round.

    `sheets` maps each `dev`/`test` page to whether it has a text layer. Each
    round takes `OWNER_CHECK_PER_KIND` raster-only pages and as many pages with
    a text layer (fewer only when a kind runs out). The draw order is fixed by
    `OWNER_CHECK_KEY`, so the extension never repeats a page of the first round.
    """
    rng = _rng(OWNER_CHECK_KEY)
    raster = sorted(p for p, text in sheets.items() if not text)
    text_layer = sorted(p for p, text in sheets.items() if text)
    rng.shuffle(raster)
    rng.shuffle(text_layer)
    n = OWNER_CHECK_PER_KIND
    return {
        "first": sorted(raster[:n] + text_layer[:n]),
        "extension": sorted(raster[n : 2 * n] + text_layer[n : 2 * n]),
    }


# --- source PDF ----------------------------------------------------------------


def check_source(data: bytes) -> None:
    if len(data) != SOURCE["bytes"] or sha256(data) != SOURCE["sha256"]:
        raise HumanSliceError(
            f"source PDF has {len(data)} bytes, sha256 {sha256(data)}; "
            f"expected {SOURCE['bytes']} bytes, {SOURCE['sha256']}"
        )


def fetch(dest: Path = DEFAULT_SOURCE_PATH, url: str = SOURCE["url"]) -> Path:
    """Download the source PDF (or reuse `dest`) and check its hash; never keep a bad file."""
    if dest.exists():
        check_source(dest.read_bytes())
        return dest
    request = urllib.request.Request(url, headers={"User-Agent": "drawing-extraction-vlm"})
    with urllib.request.urlopen(request, timeout=300) as response:
        data = response.read()
    check_source(data)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return dest


def load_source(path: Path = DEFAULT_SOURCE_PATH) -> bytes:
    if not path.exists():
        raise HumanSliceError(f"{path} missing: run `drawing-human-slice fetch` first")
    data = path.read_bytes()
    check_source(data)
    return data


# --- pages -------------------------------------------------------------------


def text_chars(document: pdfium.PdfDocument, page: int) -> int:
    return len(document[page - 1].get_textpage().get_text_range().strip())


def has_text_layer(document: pdfium.PdfDocument, page: int) -> bool:
    return text_chars(document, page) >= TEXT_LAYER_MIN_CHARS


def render_page(document: pdfium.PdfDocument, page: int, dpi: int = REFERENCE_DPI) -> bytes:
    """8-bit grayscale PNG at the reference DPI, as for synthetic sheets."""
    image = document[page - 1].render(scale=dpi / 72, grayscale=True).to_pil()
    out = io.BytesIO()
    image.save(out, format="PNG", compress_level=6)
    return out.getvalue()


def page_pdf(document: pdfium.PdfDocument, page: int) -> bytes:
    """One page as its own PDF, for the text-layer check."""
    single = pdfium.PdfDocument.new()
    try:
        single.import_pages(document, [page - 1])
        out = io.BytesIO()
        single.save(out)
        return out.getvalue()
    finally:
        single.close()


# --- lock ----------------------------------------------------------------------


@dataclass(frozen=True)
class Sheet:
    sheet_id: str
    split: str
    page: int
    text_layer: bool


def record_bytes(record: Mapping[str, Any]) -> bytes:
    return (json.dumps(record, indent=2, ensure_ascii=False) + "\n").encode()


def manifest_row(sheet: Sheet) -> dict[str, Any]:
    return {
        "sheet_id": sheet.sheet_id,
        "split": sheet.split,
        "source": "human",
        "template_group": "held_out",
        "template": "zenodo24167336",
        "degradation_level": 0,
        "text_layer": sheet.text_layer,
    }


def _read_lines(path: Path) -> list[str]:
    return path.read_text().splitlines() if path.exists() else []


def make_lock(source: bytes, data_dir: Path = DATA_DIR) -> dict[str, Any]:
    """The lock from the committed screening, drops and records (records may be partial)."""
    screening_raw = (data_dir / "screening.jsonl").read_bytes()
    screening = parse_screening(screening_raw.decode().splitlines())
    drops = parse_drops(_read_lines(data_dir / "drops.jsonl"))
    splits = assign([r.page for r in screening if r.status == "eligible"], drops)
    document = pdfium.PdfDocument(source)
    try:
        sheets = []
        for split in ("dev", "test"):
            for page in splits[split]:
                sheet = Sheet(sheet_id(page), split, page, has_text_layer(document, page))
                record_path = data_dir / "records" / f"{sheet.sheet_id}.json"
                sheets.append(
                    {
                        **asdict(sheet),
                        "sha256": {
                            "png": sha256(render_page(document, page)),
                            "record": sha256(record_path.read_bytes())
                            if record_path.exists()
                            else None,
                        },
                    }
                )
    finally:
        document.close()
    owner_check = owner_check_sample({s["page"]: s["text_layer"] for s in sheets})
    return {
        "benchmark_version": HUMAN_VERSION,
        "schema_version": SCHEMA_VERSION,
        "how": f"uv run drawing-human-slice lock --output {LOCK_FILE}",
        "source": SOURCE,
        "dpi": REFERENCE_DPI,
        "split_key": SPLIT_KEY,
        "split_sizes": SPLIT_SIZES,
        "owner_check_key": OWNER_CHECK_KEY,
        "text_layer_min_chars": TEXT_LAYER_MIN_CHARS,
        "screening_sha256": sha256(screening_raw),
        "excluded": [asdict(r) for r in screening if r.status == "excluded"],
        "drops": [asdict(d) for d in drops],
        "reserve": splits["reserve"],
        "owner_check_pages": owner_check,
        "libraries": library_versions(),
        "sheets": sheets,
    }


def lock_bytes(lock: Mapping[str, Any]) -> bytes:
    return (json.dumps(lock, indent=1, ensure_ascii=False) + "\n").encode()


def render_split(
    lock: Mapping[str, Any], split: str, output: Path, source: bytes, *, need_records: bool
) -> list[str]:
    """Write `sheets/<id>/sheet.png` (+ `sheet.pdf` when it has a text layer) and records.

    Returns hash mismatches. With `need_records`, every sheet must have a
    committed record whose hash matches the lock.
    """
    if lock.get("benchmark_version") != HUMAN_VERSION:
        raise HumanSliceError(f"lock is {lock.get('benchmark_version')!r}, code is {HUMAN_VERSION}")
    if lock["source"]["sha256"] != SOURCE["sha256"]:
        raise HumanSliceError("lock pins a different source PDF")
    entries = [s for s in lock["sheets"] if s["split"] == split]
    if not entries:
        raise HumanSliceError(f"lock has no {split!r} sheets")
    problems: list[str] = []
    document = pdfium.PdfDocument(source)
    try:
        for entry in entries:
            sid, page = entry["sheet_id"], entry["page"]
            png = render_page(document, page)
            if sha256(png) != entry["sha256"]["png"]:
                problems.append(f"{sid}: png {sha256(png)} != lock {entry['sha256']['png']}")
            folder = output / "sheets" / sid
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "sheet.png").write_bytes(png)
            if entry["text_layer"]:
                (folder / "sheet.pdf").write_bytes(page_pdf(document, page))
            meta = {"source": SOURCE, "page": page, "dpi": REFERENCE_DPI, **entry}
            (folder / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
            if need_records:
                want = entry["sha256"]["record"]
                record_path = DATA_DIR / "records" / f"{sid}.json"
                if want is None or not record_path.exists():
                    problems.append(f"{sid}: no labelled record yet")
                    continue
                data = record_path.read_bytes()
                if sha256(data) != want:
                    problems.append(f"{sid}: record {sha256(data)} != lock {want}")
                (output / "records").mkdir(parents=True, exist_ok=True)
                (output / "records" / f"{sid}.json").write_bytes(data)
    finally:
        document.close()
    return problems


def write_manifest(
    lock: Mapping[str, Any], split: str, output: Path, info: Mapping[str, Any]
) -> None:
    entries = [s for s in lock["sheets"] if s["split"] == split]
    (output / "benchmark.json").write_text(json.dumps(dict(info), indent=2) + "\n")
    with (output / "manifest.jsonl").open("w") as manifest:
        for e in entries:
            sheet = Sheet(e["sheet_id"], e["split"], e["page"], e["text_layer"])
            manifest.write(json.dumps(manifest_row(sheet)) + "\n")
