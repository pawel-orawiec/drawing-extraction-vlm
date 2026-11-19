# ADR 0001 — Sheet renderer for the synthetic generator

**Status:** accepted, 2026-11-19
**Context spec:** [`p1-0-eval-benchmark.md`](../specs/p1-0-eval-benchmark.md), section "Generator"

## Context

The P1.0 spec named `ezdxf` as the candidate renderer, subject to a spike. The
generator must:

1. draw dimensions with symmetric, deviation, limit and fit tolerances, and GD&T
   feature control frames with their symbols;
2. produce a vector PDF whose **text layer** contains every printed string, because
   the text-layer check (every ground-truth string must appear in the PDF,
   extracted by a *different* library) is the benchmark's main independent oracle;
3. be byte-deterministic for a given seed and pinned environment;
4. use only permissively licensed dependencies and redistributable fonts.

## Spike

Scripts and renders: [`spikes/0001/`](spikes/0001/).

| Requirement | `ezdxf` 1.4.5 (+ PyMuPDF backend) | `reportlab` 5.1.0 + `pypdfium2` 5.15.2 |
|---|---|---|
| Tolerances (±, deviation, limits), fits | rendered by DIMENSION entities | drawn by our own primitives |
| GD&T frames | drawn from primitives | drawn from primitives |
| GD&T glyphs ⌖ ⟂ Ⓜ ⌰ ⏥ | missing in DejaVu Sans (tofu); needs fallback fonts | rendered with Noto Sans Symbols / Symbols2 / Math |
| **Real text in PDF** | **no — all five `TextPolicy` values emit outlines; `pdftotext` returns nothing** | **yes — every probe string found by both `pypdfium2` and `pdftotext`** |
| Determinism (2 builds) | not tested (blocked by the text-layer result) | identical PDF bytes and identical PNG pixels (`invariant=1`) |
| License | ezdxf MIT; PyMuPDF **AGPL-3.0** | reportlab BSD; pypdfium2 Apache-2.0/BSD-3; PDFium BSD-3 |

![ezdxf spike](spikes/0001/ezdxf.png)
![reportlab spike](spikes/0001/reportlab.png)

The ezdxf render also showed setup errors of the spike itself (doubled `Ø`/`R`
prefixes, the default dimstyle's ×100 measurement factor, dark background).
Those are fixable and did not drive the decision; the missing text layer did.

## Decision

- Draw sheets with **reportlab** directly to vector PDF, using our own drafting
  primitives (outlines, extension and dimension lines, arrowheads, stacked
  tolerances, feature control frames, datum and surface-finish symbols, title
  block, BOM table). Build PDFs with `invariant=1`.
- Rasterize with **pypdfium2** at the reference DPI.
- The text-layer check extracts text with **pypdfium2** (and may cross-check
  with `pdftotext`), i.e. a different library from the one that wrote the PDF.
  Extraction order differs between libraries, so the check tests that each
  ground-truth string occurs in the extracted text, never reading order.
- Fonts are **committed** to the repository with their licenses, not taken from
  the system: DejaVu Sans (Bitstream Vera / DejaVu license) for text and Noto
  Sans Symbols, Symbols2 and Math (SIL OFL 1.1) for GD&T glyphs. A fixed
  glyph → font table selects the font per symbol.
- No DXF output in v1. If DXF becomes a product requirement, ezdxf can be added
  as a second writer from the same sheet description.

## Consequences

- More drafting code is ours (dimension layout, arrowheads, stacking). In
  exchange the generator controls every printed string exactly, which is what
  makes the ground truth trustworthy.
- The visual style is the generator's own; the held-out template group and the
  human-drafted FreeCAD slice exist to measure what that costs.
- PyMuPDF is not used anywhere, which keeps the repository free of AGPL code.
