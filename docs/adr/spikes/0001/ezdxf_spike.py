"""ezdxf rendering spike: tolerances, fits, GD&T glyphs, and whether text survives as text."""
import sys, subprocess
import ezdxf
from ezdxf.addons.drawing import Frontend, RenderContext, layout, config
from ezdxf.addons.drawing import pymupdf as pmb

doc = ezdxf.new("R2018", setup=True)
doc.styles.add("DEJAVU", font="DejaVuSans.ttf")
msp = doc.modelspace()
# shaft outline
for a, b in [((0, 0), (120, 0)), ((120, 0), (120, 25)), ((120, 25), (0, 25)), ((0, 25), (0, 0))]:
    msp.add_line(a, b)
ds = dict(dimstyle="EZDXF", override={"dimtxsty": "DEJAVU", "dimtxt": 3.5, "dimasz": 3})
# 1 plain linear
msp.add_linear_dim(base=(0, -12), p1=(0, 0), p2=(120, 0), **ds).render()
# 2 symmetric ±0.1
d = msp.add_linear_dim(base=(0, -24), p1=(0, 0), p2=(35, 0), **ds); d.set_tolerance(0.1, hfactor=0.7, dec=1); d.render()
# 3 deviation +0.021/0
d = msp.add_linear_dim(base=(-12, 0), p1=(0, 0), p2=(0, 25), angle=90, **ds); d.set_tolerance(0.021, 0, hfactor=0.7, dec=3); d.render()
# 4 limits 6.000/6.012
d = msp.add_linear_dim(base=(0, 40), p1=(40, 25), p2=(46, 25), **ds); d.set_limits(upper=0.012, lower=0.0, hfactor=0.7, dec=3); d.render()
# 5 diameter with fit, text override
d = msp.add_diameter_dim(center=(80, 60), radius=10, angle=45, text="%%c<> h6", **ds); d.render()
msp.add_circle((80, 60), 10)
# 6 radius + count prefix
msp.add_circle((30, 60), 3)
d = msp.add_radius_dim(center=(30, 60), radius=3, angle=30, text="4x R<>", **ds); d.render()
# 7 GD&T frame from primitives with Unicode glyphs
def fcf(x, y, cells):
    h = 6; cx = x
    for txt in cells:
        w = max(8, 2.4 * len(txt) + 3)
        msp.add_lwpolyline([(cx, y), (cx + w, y), (cx + w, y + h), (cx, y + h)], close=True)
        msp.add_text(txt, height=3.5, dxfattribs={"style": "DEJAVU"}).set_placement((cx + w / 2, y + h / 2), align=ezdxf.enums.TextEntityAlignment.MIDDLE_CENTER)
        cx += w
fcf(0, 90, ["⌖", "⌀ 0.05 Ⓜ", "A", "B"])   # position, dia, MMC
fcf(0, 100, ["⏥", "0.02"])                          # flatness
fcf(60, 90, ["↗", "0.02", "A"])                      # circular runout
fcf(60, 100, ["⟂", "0.03", "A"])                     # perpendicularity
msp.add_text("M16x1.5   1x45°   Ra 0.8   C45E   ISO 2768-m", height=3.5, dxfattribs={"style": "DEJAVU"}).set_placement((0, 115))
doc.saveas("spike.dxf")

ctx = RenderContext(doc)
for policy in [p for p in config.TextPolicy]:
    be = pmb.PyMuPdfBackend()
    cfg = config.Configuration(text_policy=policy)
    Frontend(ctx, be, config=cfg).draw_layout(msp)
    page = layout.Page(297, 210, layout.Units.mm, margins=layout.Margins.all(10))
    name = f"spike_{policy.name.lower()}"
    open(f"{name}.pdf", "wb").write(be.get_pdf_bytes(page))
    open(f"{name}.png", "wb").write(be.get_pixmap_bytes(page, fmt="png", dpi=150))
    txt = subprocess.run(["pdftotext", f"{name}.pdf", "-"], capture_output=True, text=True).stdout
    print(f"== {policy.name}: text layer -> {txt.split()[:40]!r}")
