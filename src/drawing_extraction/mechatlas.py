"""Second real `dev` source: MechAtlas drawings (spec P1.2r, phase 2).

The source is the gated Hugging Face dataset `XUXU666/MechAtlas` (CC BY 4.0),
pinned to one revision. Its file list is public; its files need the owner's
access. Only a seeded sample of drawing PDFs is fetched, into `build/` (git
ignored), never committed: the sample list, the fetched files' hashes and the
licence are committed. The drawings are `dev` only and never training data.

Steps:

1. `sample`: list `drawings/**.pdf` at the pinned revision, shuffle with a
   seeded RNG, keep the first `SAMPLE_SIZE`; write `sample.json`.
2. `fetch`: download the sampled PDFs (owner's login needed), check each is a
   PDF, record bytes and SHA-256 in `downloads.jsonl`.
3. `screen`: for the first `SCREEN_SIZE` in sample order, render page 1 at the
   reference DPI for the screener and flag text-layer words that may be a
   company name, a confidentiality mark or personal data.
"""

from __future__ import annotations

import hashlib
import io
import json
import random
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pypdfium2 as pdfium

from drawing_extraction.synth.generate import REFERENCE_DPI

VERSION = "p1.2r-mechatlas-v1"
SOURCE: dict[str, Any] = {
    "repo": "XUXU666/MechAtlas",
    "repo_type": "dataset",
    "url": "https://huggingface.co/datasets/XUXU666/MechAtlas",
    # Last commit "Prepare audited MechAtlas benchmark release (#4)", 2026-10-24.
    "revision": "4df4491915d628b18e092d8d4ffb7528cce64a10",
    "licence": "CC-BY-4.0",
    "folders": [
        "drawings/0000",
        "drawings/0001",
        "drawings/0002",
        "drawings/0003",
        "drawings/0004",
    ],
}
SAMPLE_KEY = f"{VERSION}:sample"
SAMPLE_SIZE = 200
SCREEN_SIZE = 80
DEV_SIZE = 60
DATA_DIR = Path("benchmarks/human") / VERSION
SOURCE_DIR = Path("build/sources") / VERSION
SCREEN_DIR = Path("build/p1.2r") / f"{VERSION}-screen"
PATH_RE = re.compile(r"^drawings/\d{4}/\d{8}\.pdf$")
TEXT_LAYER_MIN_CHARS = 20
THUMB_DPI = 60

# Screening rules: P1.0f rules 1-4, plus 5 (MechAtlas condition, owner
# 2026-12-05). A rule-1 or rule-5 hit stops the work for the owner.
# (Short suffixes such as AG, AB or KG are left out: they collide with datum
# letters and units on drawings.)
SCREENING_RULES = {
    1: "personal data visible",
    2: "more than one part dimensioned",
    3: "a covered value is unreadable on the reference raster",
    4: "nothing the schema can score",
    5: "company name or confidentiality mark visible",
}
STOP_RULES = (1, 5)

# Text-layer words that ask for a closer look (not a verdict; the image decides).
FLAG_PATTERNS = {
    "confidential": r"confidential|proprietary|property of|do not (copy|disclose)|"
    r"all rights reserved|copyright|\(c\)|©|trade secret|restricted",
    "company": r"\b(gmbh|ltd|limited|inc|corp|corporation|llc|plc|s\.r\.l|b\.v|sp\. z o\.o|"
    r"company|co\.,? ltd|industries|technologies)\b",
    "personal": r"[\w.+-]+@[\w-]+\.[\w.]+|\b(tel|phone|fax|mobile)\b|"
    r"\b(drawn|checked|approved|designed|signature|signed)\b",
}


class MechAtlasError(RuntimeError):
    pass


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sheet_id(path: str) -> str:
    return f"human-mechatlas-{Path(path).stem}"


# --- 1. sample -----------------------------------------------------------------


def drawing_paths(paths: Iterable[str]) -> list[str]:
    """The drawing PDFs of a listing, sorted; anything not shaped like one is dropped."""
    return sorted({p for p in paths if PATH_RE.match(p)})


def sample(paths: Iterable[str], size: int = SAMPLE_SIZE, key: str = SAMPLE_KEY) -> list[str]:
    pool = drawing_paths(paths)
    if len(pool) < size:
        raise MechAtlasError(f"only {len(pool)} drawings listed, need {size}")
    rng = random.Random(int(sha256(key.encode()), 16))
    order = list(pool)
    rng.shuffle(order)
    return order[:size]


def list_remote() -> list[str]:
    """Every path in the drawing folders at the pinned revision (public listing)."""
    from huggingface_hub import HfApi

    api = HfApi()
    out: list[str] = []
    for folder in SOURCE["folders"]:
        items = api.list_repo_tree(
            SOURCE["repo"],
            repo_type=SOURCE["repo_type"],
            path_in_repo=folder,
            revision=SOURCE["revision"],
        )
        out.extend(item.path for item in items)
    return out


def sample_document(paths: Sequence[str], pool_size: int) -> dict[str, Any]:
    return {
        "version": VERSION,
        "source": SOURCE,
        "seed_key": SAMPLE_KEY,
        "pool_size": pool_size,
        "use": "dev only; never training (spec P1.2r)",
        "sample": [{"sheet_id": sheet_id(p), "path": p} for p in paths],
    }


# --- 2. fetch ------------------------------------------------------------------

Downloader = Callable[[str, Path], Path]


def hf_downloader(path: str, dest: Path) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            SOURCE["repo"],
            path,
            repo_type=SOURCE["repo_type"],
            revision=SOURCE["revision"],
            local_dir=dest,
        )
    )


def fetch(
    paths: Sequence[str], dest: Path = SOURCE_DIR, download: Downloader = hf_downloader
) -> list[dict[str, Any]]:
    """Download each path under `dest` (reusing files already there); one row per file."""
    rows = []
    for path in paths:
        if not PATH_RE.match(path):
            raise MechAtlasError(f"not a drawing path: {path!r}")
        target = dest / path
        if not target.exists():
            got = download(path, dest)
            if got.resolve() != target.resolve():
                raise MechAtlasError(f"{path} landed at {got}, expected {target}")
        data = target.read_bytes()
        if not data.startswith(b"%PDF-"):
            target.unlink()
            raise MechAtlasError(f"{path} is not a PDF; removed")
        rows.append(
            {"sheet_id": sheet_id(path), "path": path, "bytes": len(data), "sha256": sha256(data)}
        )
    return rows


# --- 3. screen -----------------------------------------------------------------


def flags(text: str) -> dict[str, list[str]]:
    """Text-layer matches per flag kind (unique, in order of appearance)."""
    out: dict[str, list[str]] = {}
    for kind, pattern in FLAG_PATTERNS.items():
        hits = [m.group(0).strip() for m in re.finditer(pattern, text, flags=re.IGNORECASE)]
        if hits:
            out[kind] = list(dict.fromkeys(hits))
    return out


def _png(page: Any, dpi: int) -> bytes:
    image = page.render(scale=dpi / 72, grayscale=True).to_pil()
    out = io.BytesIO()
    image.save(out, format="PNG", compress_level=6)
    return out.getvalue()


def screen_row(path: str, data: bytes, out_dir: Path) -> dict[str, Any]:
    """Facts for the screener, and page-1 images: reference DPI and a thumbnail."""
    document = pdfium.PdfDocument(data)
    try:
        page = document[0]
        width, height = page.get_size()
        text = page.get_textpage().get_text_range()
        sid = sheet_id(path)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{sid}.png").write_bytes(_png(page, REFERENCE_DPI))
        (out_dir / f"{sid}.thumb.png").write_bytes(_png(page, THUMB_DPI))
        return {
            "sheet_id": sid,
            "path": path,
            "pages": len(document),
            "size_mm": [round(width / 72 * 25.4), round(height / 72 * 25.4)],
            "text_layer": len(text.strip()) >= TEXT_LAYER_MIN_CHARS,
            "text_chars": len(text.strip()),
            "flags": flags(text),
        }
    finally:
        document.close()


def screen(
    sampled: Sequence[str],
    source: Path = SOURCE_DIR,
    out_dir: Path = SCREEN_DIR,
    n: int = SCREEN_SIZE,
) -> list[dict[str, Any]]:
    return [screen_row(p, (source / p).read_bytes(), out_dir) for p in sampled[:n]]


def jsonl(rows: Iterable[Mapping[str, Any]]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
