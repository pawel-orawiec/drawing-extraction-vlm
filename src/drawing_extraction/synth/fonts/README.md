# Pinned fonts for the synthetic generator

Committed per [ADR 0001](../../../../docs/adr/0001-sheet-renderer.md) so that
rendering never depends on system fonts. The generator refuses to draw a glyph
that its assigned font does not contain (no tofu in images whose text layer
would still look correct).

| File | Role | License | Source | SHA-256 |
|---|---|---|---|---|
| `DejaVuSans.ttf` | all text, `⌀ ± ° ∥ ⏥ ○ ↗ ∠ ◎` | Bitstream Vera / DejaVu ([`LICENSE-DejaVu.txt`](LICENSE-DejaVu.txt)) | DejaVu 2.37, unmodified (Debian `fonts-dejavu-core` 2.37-8) | `ae7b7855e115a5966d8b1b3f80f254ccc117ec86f9965e202ee2940453837280` |
| `NotoSansSymbols-Regular.ttf` | `⏤ ⌭ ⌒ ⌓ ⌯ ⌰ Ⓜ Ⓛ` | SIL OFL 1.1 ([`OFL-Noto.txt`](OFL-Noto.txt)) | Noto 20201225, unmodified (Debian `fonts-noto-core` 20201225-2) | `24b615ceb7d50a2c09060664ca9e24a160c9beb6bfca0563e8359369a4bc0993` |
| `NotoSansSymbols2-Regular.ttf` | `⌖` | SIL OFL 1.1 | as above | `876598db5f1e3bef2bc77c4d94c5b0d5d2c1620be4878a06f18fb5434e331688` |
| `NotoSansMath-Regular.ttf` | `⟂` | SIL OFL 1.1 | as above | `8242bd1e55368b27e32455260754cf9aa58f3ad7ea80664b66c21f1b09910d6c` |
| `NotoSans-Italic.ttf` | lettering of held-out `iso_a3_h1` | SIL OFL 1.1 | as above | `5d7618dda819443fd07301c84adcee9fe8960c873ea5e5e1f0f59db384b78082` |
| `LiberationSans-Regular.ttf` | lettering of held-out `asme_b_h1` | SIL OFL 1.1 ([`LICENSE-Liberation.txt`](LICENSE-Liberation.txt)) | Liberation Fonts 2.1.5, unmodified (Debian `fonts-liberation` 1:2.1.5-3) | `4659bc0c58c5028dd488ec928d41d9265db43d9b669fc14ca8b0832daca7b144` |
| `LiberationMono-Regular.ttf` | lettering of selection `iso_a3_s1` (spec P1.2a) | SIL OFL 1.1 ([`LICENSE-Liberation.txt`](LICENSE-Liberation.txt)) | as above | `395fa5ab8d40c8eba390ced528744ea75a7f69aabf3e68b6f925ca0e39a27370` |

The two held-out lettering fonts never appear on `train` or `dev` sheets
(spec P1.0b); the selection lettering font appears only on selection sheets
(`dev` split, spec P1.2a). They lack the drafting symbols, which they take from the Noto
symbol fonts (`HELD_OUT_GLYPH_FONT`).

The glyph → font tables are `GLYPH_FONT` (seen) and `HELD_OUT_GLYPH_FONT` in
[`../fonts.py`](../fonts.py).
Replacing any file changes rendered sheets and therefore requires a
`GENERATOR_VERSION` bump.
