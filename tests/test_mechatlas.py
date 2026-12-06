"""MechAtlas phase-2 tooling (spec P1.2r): sample, fetch checks, screening flags."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from reportlab.lib.pagesizes import A3, landscape
from reportlab.pdfgen import canvas

from drawing_extraction import mechatlas as m

LISTING = [f"drawings/{i // 1000:04d}/{i:08d}.pdf" for i in range(3000)]


def test_sample_is_seeded_sized_and_ignores_odd_paths() -> None:
    noisy = [*LISTING, "README.md", "drawings/0000/../x.pdf", "STEP/0000/00000000.step"]
    a = m.sample(noisy, size=50)
    assert a == m.sample(reversed(noisy), size=50)
    assert len(a) == len(set(a)) == 50 and all(p in LISTING for p in a)
    assert a != sorted(a)
    assert m.sample(noisy, size=50, key="other") != a
    with pytest.raises(m.MechAtlasError, match="only"):
        m.sample(LISTING[:10], size=50)


def _pdf(text: str) -> bytes:
    out = io.BytesIO()
    c = canvas.Canvas(out, pagesize=landscape(A3))
    c.drawString(100, 100, text)
    c.save()
    return out.getvalue()


def test_fetch_records_hashes_and_refuses_non_pdfs(tmp_path: Path) -> None:
    def download(path: str, dest: Path) -> Path:
        target = dest / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"<html>login</html>" if path.endswith("1.pdf") else _pdf("PLATE"))
        return target

    rows = m.fetch([LISTING[0]], tmp_path, download)
    assert rows[0]["sheet_id"] == "human-mechatlas-00000000"
    assert rows[0]["sha256"] == m.sha256((tmp_path / LISTING[0]).read_bytes())
    with pytest.raises(m.MechAtlasError, match="not a PDF"):
        m.fetch([LISTING[1]], tmp_path, download)
    assert not (tmp_path / LISTING[1]).exists()
    with pytest.raises(m.MechAtlasError, match="not a drawing path"):
        m.fetch(["../etc/passwd"], tmp_path, download)


def test_flags_catch_marks_companies_and_people_not_drawing_text() -> None:
    assert m.flags("PLATE  Ø12 H7  ISO 2768-mK  A B C  2.5 kg  M8x1.25 6H") == {}
    found = m.flags("CONFIDENTIAL  ACME GmbH  drawn: J. Doe  j.doe@example.com")
    assert set(found) == {"confidential", "company", "personal"}


def test_screen_row_renders_and_reports(tmp_path: Path) -> None:
    row = m.screen_row(LISTING[0], _pdf("PROPRIETARY BRACKET 120.00"), tmp_path)
    assert row["pages"] == 1 and row["size_mm"] == [420, 297]
    assert row["text_layer"] and row["flags"]["confidential"] == ["PROPRIETARY"]
    assert (tmp_path / "human-mechatlas-00000000.png").exists()
