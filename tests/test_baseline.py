"""P1.1 harness without a GPU: prompt, parsing, sizing, run loop, ollama client."""

from __future__ import annotations

import io
import json
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from drawing_extraction.baseline import load_prompt, prompt_sha256
from drawing_extraction.baseline.backends import BackendError, Generation, OllamaBackend, _version
from drawing_extraction.baseline.image import resize_long_side
from drawing_extraction.baseline.latency import LatencyConfig, LatencyError, measure, percentile
from drawing_extraction.baseline.parse import parse_output
from drawing_extraction.baseline.run import RETRIES, RunConfig, RunError, run
from drawing_extraction.cli import generate_main
from drawing_extraction.evaluate import build_report, evaluate_sheets, load_benchmark
from drawing_extraction.schema import load_schema

# ---------------------------------------------------------------- prompt


@pytest.mark.parametrize("name", ["extract-v1", "extract-v2", "extract-v3"])
def test_prompt_names_every_schema_field_and_enum(name: str) -> None:
    prompt = load_prompt(name)
    schema = load_schema()
    defs = schema["$defs"]
    for key in schema["properties"]:
        assert f'"{key}"' in prompt, key
    for key in schema["properties"]["title_block"]["properties"]:
        assert f'"{key}"' in prompt, key
    for part in ("dimension", "gdt", "surface_finish", "bom_row"):
        for key in defs[part]["properties"]:
            assert f'"{key}"' in prompt, (part, key)
    for value in defs["dimension"]["properties"]["kind"]["enum"]:
        assert f'"{value}"' in prompt, value
    for value in defs["gdt"]["properties"]["characteristic"]["enum"]:
        assert f'"{value}"' in prompt, value
    assert prompt_sha256(prompt) == prompt_sha256(load_prompt(name))


# ---------------------------------------------------------------- parsing

OBJ = '{"schema_version": "drawing-extraction/v1", "dimensions": []}'


@pytest.mark.parametrize(
    "text",
    [
        OBJ,
        f"  {OBJ}\n",
        f"```json\n{OBJ}\n```",
        f"```\n{OBJ}\n```\n",
        f"<think>reasoning {{not json}}</think>\n{OBJ}",
        f"<think>x</think>```json\n{OBJ}\n```",
    ],
)
def test_parse_accepts_plain_fenced_and_after_thinking(text: str) -> None:
    parsed = parse_output(text)
    assert parsed.error is None
    assert parsed.record == json.loads(OBJ)


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("", "empty"),
        (f"Here is the JSON:\n{OBJ}", "not JSON"),  # no searching inside prose
        (f"{OBJ}\nDone.", "not JSON"),
        (OBJ[:-5], "not JSON"),  # truncated
        ("[1, 2]", "expected an object"),
        (f"```json\n{OBJ}\n```\n```json\n{OBJ}\n```", "not JSON"),  # two fences
    ],
)
def test_parse_rejects_everything_else(text: str, reason: str) -> None:
    parsed = parse_output(text)
    assert parsed.record is None
    assert parsed.error is not None and reason in parsed.error


# ---------------------------------------------------------------- sizing


def _png(size: tuple[int, int], mode: str = "L") -> bytes:
    out = io.BytesIO()
    Image.new(mode, size, 255).save(out, format="PNG")
    return out.getvalue()


def test_resize_long_side_keeps_aspect_and_mode_and_never_upscales() -> None:
    a3 = _png((3307, 2339))
    small = Image.open(io.BytesIO(resize_long_side(a3, 1024)))
    assert small.size == (1024, 724) and small.mode == "L"
    assert resize_long_side(a3, 1024) == resize_long_side(a3, 1024)
    assert Image.open(io.BytesIO(resize_long_side(a3, 5000))).size == (3307, 2339)
    portrait = Image.open(io.BytesIO(resize_long_side(_png((800, 1600)), 400)))
    assert portrait.size == (200, 400)
    with pytest.raises(ValueError):
        resize_long_side(a3, 10)


# ---------------------------------------------------------------- run loop


@pytest.fixture(scope="module")
def bench(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("bench")
    assert generate_main(["--output", str(root), "--split", "dev", "--seeds", "100000:100003"]) == 0
    return root


@dataclass
class FakeBackend:
    """Answers from the ground truth; scripted failures per sheet index."""

    records: list[dict[str, Any]]
    garbage: set[int] = field(default_factory=set)
    failing: set[int] = field(default_factory=set)
    calls: list[tuple[int, int]] = field(default_factory=list)  # (index, image width)
    digest: str = "sha256:fake"
    sheet: int = 0
    attempts: int = 0

    def describe(self) -> dict[str, Any]:
        return {"engine": "fake", "model_digest": self.digest}

    def generate(self, png: bytes, prompt: str) -> Generation:
        index = self.sheet
        self.calls.append((index, Image.open(io.BytesIO(png)).size[0]))
        if index in self.failing:
            self.attempts += 1
            if self.attempts == RETRIES:
                self.sheet, self.attempts = self.sheet + 1, 0
            raise BackendError("simulated crash")
        self.sheet += 1
        if index in self.garbage:
            return Generation("I cannot read this drawing.", 900, 7, False, 0.1)
        text = "```json\n" + json.dumps(self.records[index]) + "\n```"
        return Generation(text, 900, 400, False, 0.1)


def _records(bench: Path) -> list[dict[str, Any]]:
    return [s.record for s in load_benchmark(bench, split="dev").sheets]


def test_oracle_answers_score_perfectly(bench: Path, tmp_path: Path) -> None:
    out = tmp_path / "run"
    backend = FakeBackend(_records(bench))
    counts = run(RunConfig(bench, "dev", 1024, out), backend, {"command": ["test"]})
    assert counts == {"ok": 3, "invalid": 0, "error": 0, "skipped": 0}
    assert {w for _, w in backend.calls} == {1024}  # every image resized
    info = json.loads((out / "run.json").read_text())
    assert info["prompt_sha256"] == prompt_sha256(load_prompt())
    assert info["long_side_px"] == 1024 and info["backend"]["engine"] == "fake"
    benchmark = load_benchmark(bench, split="dev")
    report = build_report(
        benchmark, evaluate_sheets(benchmark, out / "predictions"), predictions=out / "predictions"
    )
    assert report["overall"]["metrics"]["critical.f1"] == 1.0
    assert report["overall"]["metrics"]["schema_validity_rate"] == 1.0


def test_failures_are_kept_and_counted_not_dropped(bench: Path, tmp_path: Path) -> None:
    out = tmp_path / "run"
    backend = FakeBackend(_records(bench), garbage={1}, failing={2})
    counts = run(RunConfig(bench, "dev", 2048, out), backend)
    assert counts == {"ok": 1, "invalid": 1, "error": 1, "skipped": 0}
    rows = [json.loads(line) for line in (out / "sheets.jsonl").read_text().splitlines()]
    assert [r["status"] for r in rows] == ["ok", "invalid", "error"]
    assert sum(1 for k in rows[2] if k.startswith("error_")) == RETRIES
    assert (out / "raw" / f"{rows[1]['sheet_id']}.txt").read_text().startswith("I cannot")
    assert sorted(p.stem for p in (out / "predictions").glob("*.json")) == [rows[0]["sheet_id"]]
    benchmark = load_benchmark(bench, split="dev")
    report = build_report(
        benchmark, evaluate_sheets(benchmark, out / "predictions"), predictions=out / "predictions"
    )
    assert report["overall"]["n_sheets"] == 3  # failed sheets are scored as invalid
    assert report["overall"]["metrics"]["schema_validity_rate"] == pytest.approx(1 / 3)


def test_resume_skips_done_sheets_and_refuses_a_changed_config(bench: Path, tmp_path: Path) -> None:
    out = tmp_path / "run"
    records = _records(bench)
    run(RunConfig(bench, "dev", 1024, out, limit=2), FakeBackend(records))
    with pytest.raises(RunError, match="already holds a run"):
        run(RunConfig(bench, "dev", 1024, out), FakeBackend(records))
    with pytest.raises(RunError, match="long_side_px"):
        run(RunConfig(bench, "dev", 2048, out, resume=True), FakeBackend(records))
    with pytest.raises(RunError, match="model differs"):
        run(RunConfig(bench, "dev", 1024, out, resume=True), FakeBackend(records, digest="x"))
    counts = run(RunConfig(bench, "dev", 1024, out, resume=True), FakeBackend(records[2:]))
    assert counts == {"ok": 1, "invalid": 0, "error": 0, "skipped": 2}


def test_test_split_needs_explicit_permission(bench: Path, tmp_path: Path) -> None:
    with pytest.raises(RunError, match="refusing to run on test"):
        run(RunConfig(bench, "test", 1024, tmp_path / "run"), FakeBackend([]))


# ---------------------------------------------------------------- ollama client


@pytest.fixture()
def fake_ollama() -> Iterator[tuple[str, list[dict[str, Any]], dict[str, Any]]]:
    requests: list[dict[str, Any]] = []
    reply: dict[str, Any] = {
        "message": {"content": OBJ},
        "prompt_eval_count": 2100,
        "eval_count": 30,
        "done_reason": "stop",
    }

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: dict[str, Any]) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path == "/api/version":
                self._send(200, {"version": "9.9.9"})
            else:
                self._send(200, {"models": [{"name": "m:1", "digest": "abc"}]})

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append({"path": self.path, **body})
            if self.path == "/api/show":
                self._send(200, {"license": "Apache License\nVersion 2.0", "details": {}})
            elif reply.get("status"):
                self._send(reply["status"], {"error": "boom"})
            else:
                self._send(200, reply)

        def log_message(self, *args: Any) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", requests, reply
    finally:
        server.shutdown()


def test_ollama_backend_sends_greedy_request_with_image(
    fake_ollama: tuple[str, list[dict[str, Any]], dict[str, Any]],
) -> None:
    host, requests, reply = fake_ollama
    backend = OllamaBackend("m:1", host=host, max_new_tokens=123)
    generation = backend.generate(b"PNGDATA", "PROMPT")
    sent = requests[-1]
    assert sent["path"] == "/api/chat" and sent["stream"] is False and sent["think"] is False
    assert sent["options"]["temperature"] == 0 and sent["options"]["num_predict"] == 123
    assert sent["messages"][0]["content"] == "PROMPT"
    assert sent["messages"][0]["images"] == ["UE5HREFUQQ=="]
    assert generation.text == OBJ and generation.prompt_tokens == 2100
    assert not generation.truncated

    info = backend.describe()
    assert info["engine_version"] == "9.9.9" and info["model_digest"] == "abc"
    assert info["license_first_line"] == "Apache License"

    reply["done_reason"] = "length"
    assert backend.generate(b"x", "p").truncated
    reply["status"] = 500
    with pytest.raises(BackendError, match="HTTP 500"):
        backend.generate(b"x", "p")


def test_ollama_backend_reports_unreachable_server() -> None:
    backend = OllamaBackend("m:1", host="http://127.0.0.1:9", timeout=2)
    with pytest.raises(BackendError):
        backend.generate(b"x", "p")


# ---------------------------------------------------------------- transformers helpers


def test_transformers_backend_helpers_without_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from drawing_extraction.baseline import backends

    assert backends._as_list(None) == []
    assert backends._as_list(7) == [7]
    assert backends._as_list([1, 2]) == [1, 2]
    card = tmp_path / "README.md"
    card.write_text("---\nlicense: apache-2.0\npipeline_tag: image-text-to-text\n---\n# Model\n")
    hub = pytest.importorskip("huggingface_hub")
    monkeypatch.setattr(hub, "hf_hub_download", lambda *a, **k: str(card))
    assert backends._hf_license("org/model", "abc") == "apache-2.0"


# ---------------------------------------------------------------- latency


def test_percentile_is_nearest_rank_and_observed() -> None:
    values = [float(v) for v in range(1, 201)]
    assert percentile(values, 50) == 100.0
    assert percentile(values, 95) == 190.0
    assert percentile(values, 99) == 198.0
    assert percentile(values, 100) == 200.0
    assert percentile([3.0], 99) == 3.0
    with pytest.raises(ValueError):
        percentile([], 50)


@dataclass
class TimedBackend:
    calls: int = 0

    def describe(self) -> dict[str, Any]:
        return {"engine": "fake"}

    def generate(self, png: bytes, prompt: str) -> Generation:
        self.calls += 1
        return Generation("{}", 900, 100 + self.calls, False, 0.001 * self.calls)


def test_latency_needs_rule_1_counts_and_separates_warmup(bench: Path, tmp_path: Path) -> None:
    out = tmp_path / "latency.json"
    with pytest.raises(LatencyError, match="warmup"):
        measure(LatencyConfig(bench, 2048, out, warmup=19), TimedBackend())
    with pytest.raises(LatencyError, match="timed"):
        measure(LatencyConfig(bench, 2048, out, timed=199), TimedBackend())
    backend = TimedBackend()
    result = measure(LatencyConfig(bench, 2048, out), backend)
    assert backend.calls == 220
    phases = [r["phase"] for r in result["requests"]]
    assert phases == ["warmup"] * 20 + ["timed"] * 200
    seconds = result["summary"]["seconds_per_sheet"]
    assert seconds["n"] == 200 and seconds["min"] == pytest.approx(0.021)
    assert seconds["p50"] == pytest.approx(0.120) and seconds["p99"] == pytest.approx(0.218)
    # dev sheets are cycled
    ids = [r["sheet_id"] for r in result["requests"]]
    assert ids[0] == ids[len(set(ids))]
    assert json.loads(out.read_text())["timed_requests"] == 200
    with pytest.raises(LatencyError, match="never overwritten"):
        measure(LatencyConfig(bench, 2048, out), TimedBackend())


def test_version_of_missing_package_is_none() -> None:
    assert _version("pytest") is not None
    assert _version("no-such-package-xyz") is None


# ---------------------------------------------------------------- adapters (P1.2)


def _adapter(root: Path, weights: bytes = b"w") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    config = {"base_model_name_or_path": "Qwen/Qwen3.5-4B", "peft_type": "LORA", "r": 16}
    (root / "adapter_config.json").write_text(json.dumps(config))
    (root / "adapter_model.safetensors").write_bytes(weights)
    return root


def test_adapter_identity_hashes_files_and_rejects_incomplete(tmp_path: Path) -> None:
    from drawing_extraction.baseline import backends

    identity = backends.adapter_identity(_adapter(tmp_path / "a"))
    assert identity["peft_type"] == "LORA" and identity["r"] == 16
    assert identity["base_model"] == "Qwen/Qwen3.5-4B"
    assert set(identity["sha256"]) == {"adapter_config.json", "adapter_model.safetensors"}
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "adapter_config.json").write_text("{}")
    with pytest.raises(BackendError, match=r"adapter_model\.safetensors"):
        backends.adapter_identity(tmp_path / "b")


def test_adapter_changes_the_resume_digest(tmp_path: Path) -> None:
    from drawing_extraction.baseline import backends

    one = backends._digest_with_adapter("rev", _adapter(tmp_path / "one", b"1"))
    two = backends._digest_with_adapter("rev", _adapter(tmp_path / "two", b"2"))
    assert backends._digest_with_adapter("rev", None) == "rev"
    assert one is not None and one.startswith("rev+adapter:") and one != two
    merged = backends._digest_with_adapter("rev", _adapter(tmp_path / "one", b"1"), merged=True)
    assert merged == f"{one}+merged"


def test_merge_adapter_needs_an_adapter(tmp_path: Path) -> None:
    from drawing_extraction.cli import latency_main, predict_main

    argv = ["--benchmark", str(tmp_path), "--split", "dev", "--backend", "transformers"]
    argv += ["--model", "m", "--long-side", "2048", "--output", str(tmp_path / "o")]
    assert predict_main([*argv, "--merge-adapter"]) == 2
    argv = ["--benchmark", str(tmp_path), "--model", "m", "--revision", "r"]
    argv += ["--long-side", "2048", "--output", str(tmp_path / "o.json")]
    assert latency_main([*argv, "--merge-adapter"]) == 2


def test_predict_refuses_adapter_with_ollama(tmp_path: Path) -> None:
    from drawing_extraction.cli import predict_main

    argv = ["--benchmark", str(tmp_path), "--split", "dev", "--backend", "ollama"]
    argv += ["--model", "m", "--long-side", "2048", "--output", str(tmp_path / "o")]
    assert predict_main([*argv, "--adapter", str(tmp_path)]) == 2


def test_adapter_mismatches_catches_unloaded_lora() -> None:
    torch = pytest.importorskip("torch")
    from drawing_extraction.baseline.backends import adapter_mismatches

    a = torch.ones(2, 3)
    saved = {"base_model.model.m.layers.0.q.lora_A.weight": a}
    good = {"base_model.model.m.layers.0.q.lora_A.default.weight": a.clone()}
    assert adapter_mismatches(good, saved) == []
    zeroed = {"base_model.model.m.layers.0.q.lora_A.default.weight": torch.zeros(2, 3)}
    assert adapter_mismatches(zeroed, saved) == [
        "base_model.model.m.layers.0.q.lora_A.weight: value differs"
    ]
    renamed = {"base_model.model.layers.0.q.lora_A.default.weight": a.clone()}
    assert "not in the model" in adapter_mismatches(renamed, saved)[0]
    assert adapter_mismatches(good, {}) == ["adapter holds no tensors"]


def test_tensor_mismatches_reports_missing_extra_and_changed() -> None:
    torch = pytest.importorskip("torch")
    from drawing_extraction.engine.checkpoint import tensor_mismatches

    a = {"x": torch.ones(2, dtype=torch.bfloat16), "y": torch.zeros(3, dtype=torch.bfloat16)}
    assert tensor_mismatches(a, {k: v.clone() for k, v in a.items()}) == []
    changed = {"x": a["x"].clone(), "z": torch.zeros(1)}
    changed["x"][0] = 1.0078125  # one BF16 step away from 1.0
    problems = tensor_mismatches(a, changed)
    assert problems == ["y: missing after reload", "z: unexpected after reload", "x: differs"]
    assert tensor_mismatches(a, {"x": a["x"].float(), "y": a["y"]}) == ["x: differs"]
    assert tensor_mismatches({}, {}) == ["model holds no tensors"]


def test_file_hashes_skip_the_card(tmp_path: Path) -> None:
    import hashlib

    from drawing_extraction.engine.checkpoint import CHECKPOINT_CARD, file_hashes

    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.bin").write_bytes(b"abc")
    (tmp_path / CHECKPOINT_CARD).write_text("{}")
    assert file_hashes(tmp_path) == {"sub/a.bin": hashlib.sha256(b"abc").hexdigest()}


def test_checkpoint_tensors_keep_base_names() -> None:
    torch = pytest.importorskip("torch")
    from drawing_extraction.baseline.backends import BackendError
    from drawing_extraction.engine.checkpoint import checkpoint_tensors

    emb = torch.ones(4, 2, dtype=torch.bfloat16)
    base = {
        "model.language_model.embed_tokens.weight": emb,
        "model.language_model.layers.0.q.weight": torch.zeros(2, 2, dtype=torch.bfloat16),
        "mtp.fc.weight": torch.ones(2, dtype=torch.bfloat16),
    }
    merged = {
        "model.language_model.embed_tokens.weight": emb.clone(),
        "model.language_model.layers.0.q.weight": torch.full((2, 2), 0.5, dtype=torch.bfloat16),
        "lm_head.weight": emb.clone(),  # tied
    }
    out, changed = checkpoint_tensors(base, merged)
    assert set(out) == set(base) and changed == 1
    assert torch.equal(out["mtp.fc.weight"], base["mtp.fc.weight"])

    # The bug this guards against: names mangled by save_pretrained after a PEFT merge.
    mangled = {
        k.replace("model.language_model.", "model.language_model.language_model."): v
        for k, v in merged.items()
    }
    with pytest.raises(BackendError, match="do not match"):
        checkpoint_tensors(base, mangled)
    untied = {**merged, "lm_head.weight": torch.zeros(4, 2, dtype=torch.bfloat16)}
    with pytest.raises(BackendError, match=r"lm_head\.weight: not in the base"):
        checkpoint_tensors(base, untied)
    wrong = {**merged, "model.language_model.layers.0.q.weight": torch.zeros(2, 3)}
    with pytest.raises(BackendError, match="shape"):
        checkpoint_tensors(base, wrong)

    # An FP32 base tensor rounded to BF16 on load and untouched by the merge keeps FP32.
    a_log = torch.tensor([0.1, 0.2], dtype=torch.float32)
    base32 = {**base, "model.language_model.layers.0.A_log": a_log}
    out, changed = checkpoint_tensors(
        base32, {**merged, "model.language_model.layers.0.A_log": a_log.to(torch.bfloat16)}
    )
    assert out["model.language_model.layers.0.A_log"].dtype == torch.float32 and changed == 1
    moved = {**merged, "model.language_model.layers.0.A_log": torch.zeros(2, dtype=torch.bfloat16)}
    with pytest.raises(BackendError, match="differs from the base"):
        checkpoint_tensors(base32, moved)
