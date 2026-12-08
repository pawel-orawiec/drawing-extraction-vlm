# P1.4 release audit (2026-12-08)

Checks before the repository is made public (spec
[`p1-4-publication.md`](../specs/p1-4-publication.md), part 4). Audited commit:
`0588e17` (173 commits in history); this file is committed after it.

| Check | Result |
|---|---|
| Privacy scan, tree at HEAD (program's private term list, kept outside this repository) | 2 term groups hit, both false positives: a mechanical part name in the titles of the CC BY 4.0 real drawings, and numeric strings in tolerance values, floats and hashes. No other hits. |
| Privacy scan, history (all commits, messages, author and committer identities) | Same two false-positive groups, plus the local home path (`/home/<user>/.cache/vllm/…`) in vLLM server logs of 7 older commits (P1.3, P2.1, P2.2b results). At HEAD the path is replaced by `~/` (commit `c143991`); the history keeps it. Rewriting history is the owner's decision. |
| E-mail addresses at HEAD | One: `j.doe@example.com`, a placeholder in a test. |
| Tokens in history (Hugging Face, OpenAI, AWS, GitHub, Google key patterns) | None. |
| Commit identities | All GitHub no-reply addresses of one account (same account number), before and after its rename: 167 commits `…+PawelML@users.noreply.github.com`, the commits of 2026-12-08 `…+pawel-orawiec@users.noreply.github.com`. The schema's `$id` keeps the old account name (an identifier; changing it would be a schema change). |
| Client, confidential or employer drawings | None: training data is generated; the only real drawings are the CC BY 4.0 Zenodo slice. |
| Licence | [`LICENSE`](../../LICENSE): Apache-2.0 (owner, 2026-12-08); `pyproject.toml` declares it. |
| Third-party material and provenance | [`NOTICE.md`](../../NOTICE.md): real-drawing slice (CC BY 4.0, attribution and changes), fonts (DejaVu licence, SIL OFL 1.1, licence texts next to the fonts), base models and teacher (Apache-2.0), model-made evaluation labels (evaluation only; provider terms in spec P1.0f), MechAtlas path list (no drawings), dependency licences from package metadata. |
| Model cards | [`docs/model-cards/`](../model-cards/): merged 2B BF16 and W4A16. Not uploaded. |
| Claims about outside projects | One: transformers' `load_adapter` on Qwen3.5 ([`journey.md`](../journey.md), "What went wrong"). Upstream-status block next to it, checked 2026-12-08, verdict UNVERIFIED (behaviour not re-run on `v5.27.0`; the same key rule and warning-only report are still in the code; no issue or PR found). |
| Clean clone outside the workspace (`git clone`, `uv sync --dev`) | `ruff format --check`, `ruff check`, `mypy` pass; `pytest`: 434 passed, 9 skipped (8 need the GPU extras, `torch` or `huggingface_hub`, which a CPU clone does not install; 1 is a generator case without fits). In the workspace with the extras: 478 passed, 1 skipped. |
| Summaries regenerate byte-identical in the clean clone | `scripts/test_summary.py` and `scripts/p1_4_unit_economics.py`: `git diff --exit-code` clean. |
| README numbers | `tests/test_readme_numbers.py` checks every result number of the README against `artifacts/test/summary.json`, the P1.3/P2.2 `run.json` files and `artifacts/p1.4/unit-economics.json`. |
| Size | 35,080 tracked files, 126.6 MB (artifacts 118.7 MB); largest file 1.4 MB (`artifacts/p1.3/e0-torch-bf16/4b/c1/vram.jsonl`); `.git` 42 MB. No trimming done: artifacts are evidence. |

Not done in this gate (owner's approval first): `git push`, making the
repository public, uploading the weights or cards to Hugging Face.
