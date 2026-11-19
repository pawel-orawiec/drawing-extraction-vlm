"""Spike B: reportlab vector PDF with real text; pypdfium2 raster + independent text extraction."""
import hashlib, subprocess, sys
from reportlab.pdfgen import canvas
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import pypdfium2 as pdfium

F = dict(zip(["text", "sym", "sym2", "math"], sys.argv[1:5]))
for name, path in F.items():
    pdfmetrics.registerFont(TTFont(name, path))

def arrow(c, x, y, dx):  # filled arrowhead pointing in +dx direction
    p = c.beginPath(); p.moveTo(x, y); p.lineTo(x - dx * 3 * mm, y + 0.9 * mm); p.lineTo(x - dx * 3 * mm, y - 0.9 * mm); p.close()
    c.drawPath(p, fill=1, stroke=0)

def linear_dim(c, x1, x2, y_part, y_dim, text, tol=None):
    c.setLineWidth(0.18 * mm)
    for x in (x1, x2):
        c.line(x, y_part - 1 * mm, x, y_dim - 2 * mm)
    c.line(x1, y_dim, x2, y_dim); arrow(c, x1, y_dim, -1); arrow(c, x2, y_dim, 1)
    c.setFont("text", 3.5 * mm); w = c.stringWidth(text, "text", 3.5 * mm)
    xm = (x1 + x2) / 2 - w / 2; c.drawString(xm, y_dim + 1 * mm, text)
    if tol:  # stacked deviations, 0.7 height
        c.setFont("text", 2.45 * mm)
        c.drawString(xm + w + 0.6 * mm, y_dim + 3.2 * mm, tol[0]); c.drawString(xm + w + 0.6 * mm, y_dim + 0.8 * mm, tol[1])

def fcf(c, x, y, cells):  # cells: list of [(font, text), ...]
    h = 6 * mm; cx = x
    for runs in cells:
        w = max(8 * mm, sum(c.stringWidth(t, f, 3.5 * mm) for f, t in runs) + 3 * mm)
        c.rect(cx, y, w, h); tx = cx + 1.5 * mm
        for f, t in runs:
            c.setFont(f, 3.5 * mm); c.drawString(tx, y + 1.7 * mm, t); tx += c.stringWidth(t, f, 3.5 * mm)
        cx += w

def build(path):
    c = canvas.Canvas(path, pagesize=(297 * mm, 210 * mm), invariant=1, pageCompression=1)
    c.setLineWidth(0.5 * mm); c.rect(60 * mm, 60 * mm, 120 * mm, 25 * mm)
    linear_dim(c, 60 * mm, 180 * mm, 60 * mm, 45 * mm, "120")
    linear_dim(c, 60 * mm, 95 * mm, 60 * mm, 33 * mm, "35", ("+0.021", "0"))
    c.setFont("text", 3.5 * mm); c.drawString(130 * mm, 95 * mm, "⌀20 h6   4x R3   M16x1.5   1x45°   Ra 0.8   ±0.1")
    fcf(c, 60 * mm, 120 * mm, [[("sym2", "⌖")], [("sym", "⌀"), ("text", " 0.05 "), ("sym", "Ⓜ")], [("text", "A")], [("text", "B")]])
    fcf(c, 60 * mm, 130 * mm, [[("math", "⟂")], [("text", "0.03")], [("text", "A")]])
    fcf(c, 130 * mm, 120 * mm, [[("sym", "⌰")], [("text", "0.02")], [("text", "A")]])
    fcf(c, 130 * mm, 130 * mm, [[("sym", "⏥")], [("text", "0.02")]])
    c.showPage(); c.save()

hashes = []
for i in range(2):
    build(f"rl_{i}.pdf")
    doc = pdfium.PdfDocument(f"rl_{i}.pdf"); page = doc[0]
    img = page.render(scale=200 / 72).to_pil(); img.save(f"rl_{i}.png")
    text = page.get_textpage().get_text_range()
    hashes.append((hashlib.sha256(open(f"rl_{i}.pdf", "rb").read()).hexdigest()[:12], hashlib.sha256(img.tobytes()).hexdigest()[:12]))
print("pypdfium2 text:", repr(text))
print("pdftotext    :", repr(subprocess.run(["pdftotext", "rl_0.pdf", "-"], capture_output=True, text=True).stdout))
print("deterministic pdf/png:", hashes, hashes[0] == hashes[1])
for needle in ["120", "35", "+0.021", "0.05", "h6", "M16x1.5", "⌖", "Ⓜ", "⟂", "±0.1"]:
    print(f"  {needle!r:>12} in text layer: {needle in text}")
