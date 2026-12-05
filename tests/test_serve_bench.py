"""P1.3 serving benchmark: closed loop, batching, GPU memory sampling (no GPU needed)."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from drawing_extraction.baseline.backends import Generation, batch_generations
from drawing_extraction.baseline.image import resize_long_side
from drawing_extraction.cli import generate_main
from drawing_extraction.engine.serve_bench import (
    BenchConfig,
    Request,
    ServeBenchError,
    TorchBatchEngine,
    VramSampler,
    closed_loop,
    default_counts,
    first_timed_answers,
    parse_compute_apps,
    process_tree,
    run_bench,
    summarize_run,
    truncated_first_answers,
)
from drawing_extraction.evaluate import load_benchmark


def _gen(text: str = "{}", tokens: int = 10, truncated: bool = False) -> Generation:
    return Generation(text, 100, tokens, truncated, 0.0)


@dataclass
class SlowSend:
    """Sleeps a little and tracks how many requests are in flight."""

    delay: float = 0.002
    fail_at: int | None = None
    truncate_at: int | None = None
    calls: int = 0
    in_flight: int = 0
    max_in_flight: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)

    def __call__(self, png: bytes) -> Generation:
        with self.lock:
            self.calls += 1
            n = self.calls
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
        time.sleep(self.delay)
        with self.lock:
            self.in_flight -= 1
        if n == self.fail_at:
            raise OSError("connection reset")
        return _gen(png.decode(), truncated=n == self.truncate_at)


ITEMS = [(f"s{i}", f"answer {i}".encode()) for i in range(5)]


def test_default_counts_follow_the_spec() -> None:
    assert default_counts(1) == (20, 200)
    assert default_counts(8) == (20, 200)
    assert default_counts(32) == (64, 320)


def test_closed_loop_phases_and_concurrency() -> None:
    send = SlowSend()
    records = closed_loop(send, ITEMS, concurrency=4, warmup=8, timed=20)
    phases = [r.phase for r in records]
    assert phases[:8] == ["warmup"] * 8 and phases[8:28] == ["timed"] * 20
    assert set(phases[28:]) <= {"cooldown"}
    assert [r.index for r in records] == list(range(len(records)))
    assert send.max_in_flight == 4
    # sheets are cycled in a fixed order; the answer belongs to the sheet sent
    assert all(r.sheet_id == f"s{r.index % 5}" for r in records)
    assert all(r.generation.text == f"answer {r.index % 5}" for r in records)
    # every timed request ran while all four clients were busy: cooldown covers the tail
    last_timed_end = max(r.end for r in records if r.phase == "timed")
    assert sum(r.phase == "cooldown" and r.start < last_timed_end for r in records) >= 1


def test_closed_loop_aborts_on_error_or_truncation() -> None:
    with pytest.raises(ServeBenchError, match="connection reset"):
        closed_loop(SlowSend(fail_at=7), ITEMS, concurrency=3, warmup=2, timed=20)
    with pytest.raises(ServeBenchError, match="truncated"):
        closed_loop(SlowSend(truncate_at=3), ITEMS, concurrency=2, warmup=2, timed=20)
    with pytest.raises(ServeBenchError, match="concurrency"):
        closed_loop(SlowSend(), ITEMS, concurrency=0, warmup=2, timed=20)


def test_closed_loop_keeps_truncated_answers_when_allowed() -> None:
    # one client, so call 3 is request 2: the first timed answer of sheet s2
    records = closed_loop(
        SlowSend(truncate_at=3), ITEMS, concurrency=1, warmup=2, timed=20, allow_truncated=True
    )
    assert sum(r.phase == "timed" for r in records) == 20
    assert [r.index for r in records if r.generation.truncated] == [2]
    assert truncated_first_answers(records) == ["s2"]
    assert summarize_run(records)["truncated"] == 1


def _req(i: int, phase: str, start: float, end: float, sid: str = "a", tokens: int = 10) -> Request:
    return Request(i, phase, sid, start, end, _gen(sid, tokens))


def test_summary_uses_the_timed_window_only() -> None:
    records = [
        _req(0, "warmup", 0.0, 1.0),
        _req(1, "timed", 1.0, 3.0, tokens=20),
        _req(2, "timed", 2.0, 5.0, tokens=30),
        _req(3, "cooldown", 4.0, 9.0),
    ]
    s = summarize_run(records)
    assert s["window_seconds"] == pytest.approx(4.0)
    assert s["documents_per_second"] == pytest.approx(0.5)
    assert s["output_tokens_per_second"] == pytest.approx(12.5)
    assert s["seconds_per_request"]["max"] == pytest.approx(3.0)
    assert s["ms_per_output_token"]["min"] == pytest.approx(100.0)
    with pytest.raises(ServeBenchError):
        summarize_run([_req(0, "warmup", 0.0, 1.0)])


def test_first_timed_answer_per_sheet_must_cover_all() -> None:
    records = [
        _req(0, "warmup", 0, 1, "a"),
        _req(1, "timed", 1, 2, "a"),
        _req(2, "timed", 1, 2, "b"),
        _req(3, "timed", 2, 3, "a"),
    ]
    records[1] = Request(1, "timed", "a", 1, 2, _gen("first"))
    assert first_timed_answers(records, ["a", "b"]) == {"a": "first", "b": "b"}
    with pytest.raises(ServeBenchError, match="no timed answer"):
        first_timed_answers(records, ["a", "b", "c"])


def test_parse_compute_apps_sums_per_pid() -> None:
    text = "123, 4000\n456, 100\n123, 24\n\n"
    assert parse_compute_apps(text) == {123: 4024, 456: 100}


def test_process_tree_from_proc(tmp_path: Path) -> None:
    # pid (comm) state ppid; a comm with spaces and a ')' must not confuse the parser
    for pid, comm, ppid in [
        (10, "vllm", 1),
        (11, "Engine Core (x)", 10),
        (12, "w", 11),
        (20, "o", 1),
    ]:
        (tmp_path / str(pid)).mkdir()
        (tmp_path / str(pid) / "stat").write_text(f"{pid} ({comm}) S {ppid} 0 0\n")
    assert process_tree(10, tmp_path) == {10, 11, 12}
    assert process_tree(20, tmp_path) == {20}


def test_vram_sampler_counts_only_the_tree() -> None:
    readings = iter([{10: 100, 11: 900, 99: 5000}, {11: 1200}, {10: 50, 11: 300}])
    sampler = VramSampler(10, query=lambda: next(readings), tree=lambda root: {10, 11})
    for _ in range(3):
        sampler.sample()
    assert [s["mib"] for s in sampler.samples] == [1000, 1200, 350]
    assert sampler.others == {99}
    t = [s["t"] for s in sampler.samples]
    assert sampler.peak_between(t[0], t[2]) == 1200
    assert sampler.peak_between(t[2], t[2]) == 350
    with pytest.raises(ServeBenchError, match="no GPU memory sample"):
        sampler.peak_between(t[2] + 1, t[2] + 2)


def test_batch_generations_cut_at_first_stop() -> None:
    stop = {7, 8}
    rows = [[1, 2, 7, 0, 0], [3, 8, 0, 0, 0], [4, 5, 6, 6, 6]]
    out = batch_generations(rows, stop, max_new_tokens=5, prompt_tokens=[11, 12, 13], seconds=2)
    assert [kept for kept, _ in out] == [[1, 2, 7], [3, 8], [4, 5, 6, 6, 6]]
    assert [g.output_tokens for _, g in out] == [3, 2, 5]
    assert [g.truncated for _, g in out] == [False, False, True]
    assert [g.prompt_tokens for _, g in out] == [11, 12, 13]


@dataclass
class FakeBatchBackend:
    sizes: list[int] = field(default_factory=list)
    fail: bool = False

    def describe(self) -> dict[str, Any]:
        return {"engine": "fake-torch"}

    def generate_batch(self, pngs: Sequence[bytes], prompt: str) -> list[Generation]:
        self.sizes.append(len(pngs))
        time.sleep(0.005)
        if self.fail:
            raise RuntimeError("out of memory at batch")
        return [_gen(png.decode()) for png in pngs]


def test_torch_batch_engine_batches_waiting_requests() -> None:
    backend = FakeBatchBackend()
    engine = TorchBatchEngine(backend, max_batch=4)
    records = closed_loop(
        lambda png: engine.send(png, "p"), ITEMS, concurrency=4, warmup=4, timed=40
    )
    assert all(r.generation.text == f"answer {r.index % 5}" for r in records)
    assert max(backend.sizes) == 4 and all(1 <= s <= 4 for s in backend.sizes)
    assert sum(backend.sizes) == len(records)
    assert engine.describe()["max_batch"] == 4
    failing = TorchBatchEngine(FakeBatchBackend(fail=True), max_batch=2)
    with pytest.raises(ServeBenchError, match="out of memory"):
        closed_loop(lambda png: failing.send(png, "p"), ITEMS, concurrency=2, warmup=0, timed=4)


# ---------------------------------------------------------------- end to end


@pytest.fixture(scope="module")
def bench(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("bench")
    assert generate_main(["--output", str(root), "--split", "dev", "--seeds", "100000:100003"]) == 0
    return root


@dataclass
class OracleEngine:
    """Answers each resized image with its ground-truth record (compact JSON)."""

    answers: dict[bytes, str]
    lock: threading.Lock = field(default_factory=threading.Lock)

    def describe(self) -> dict[str, Any]:
        return {"engine": "oracle"}

    def send(self, png: bytes, prompt: str) -> Generation:
        time.sleep(0.001)
        return _gen(self.answers[png])


def _oracle(bench: Path, long_side: int) -> OracleEngine:
    answers = {}
    for sheet in load_benchmark(bench, split="dev").sheets:
        png = (bench / "sheets" / sheet.sheet_id / "sheet.png").read_bytes()
        answers[resize_long_side(png, long_side)] = json.dumps(sheet.record)
    return OracleEngine(answers)


def _sampler() -> VramSampler:
    return VramSampler(1, interval=0.001, query=lambda: {1: 4096}, tree=lambda root: {1})


def test_run_bench_writes_timing_vram_and_predictions(bench: Path, tmp_path: Path) -> None:
    out = tmp_path / "c2"
    config = BenchConfig(bench, "dev", 512, concurrency=2, output=out)
    header = run_bench(config, _oracle(bench, 512), 1, {"git_commit": "x"}, sampler=_sampler())
    s = header["summary"]
    assert header["warmup_requests"] == 20 and header["timed_requests"] == 200
    assert s["timed_requests"] == 200 and s["peak_vram_mib"] == 4096
    assert s["unparseable_answers"] == 0 and header["git_commit"] == "x"
    assert s["truncated_scored_answers"] == 0 and s["truncated_sheets"] == []
    sheets = [x.sheet_id for x in load_benchmark(bench, split="dev").sheets]
    assert sorted(p.stem for p in (out / "predictions").iterdir()) == sorted(sheets)
    rows = [json.loads(line) for line in (out / "requests.jsonl").read_text().splitlines()]
    assert sum(r["phase"] == "timed" for r in rows) == 200
    assert (out / "vram.jsonl").read_text()
    with pytest.raises(ServeBenchError, match="never overwritten"):
        run_bench(config, _oracle(bench, 512), 1, sampler=_sampler())


def test_run_bench_rules(bench: Path, tmp_path: Path) -> None:
    engine = _oracle(bench, 512)
    with pytest.raises(ServeBenchError, match="test"):
        run_bench(BenchConfig(bench, "test", 512, 1, tmp_path / "t"), engine, 1)
    with pytest.raises(ServeBenchError, match="rule 1"):
        run_bench(BenchConfig(bench, "dev", 512, 1, tmp_path / "w", warmup=19), engine, 1)
    with pytest.raises(ServeBenchError, match="rule 1"):
        run_bench(BenchConfig(bench, "dev", 512, 1, tmp_path / "w", timed=199), engine, 1)


def test_kv_budget_for_the_qwen35_2b_layout() -> None:
    from drawing_extraction.engine.kv_budget import kv_cache_bytes, per_sequence_bytes

    config = {
        "text_config": {
            "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 6,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "linear_num_value_heads": 16,
            "linear_num_key_heads": 16,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "mamba_ssm_dtype": "float32",
        }
    }
    kv = 6 * 2 * 2 * 256 * 2 * 9728  # full-attention K/V, BF16
    state = 18 * (16 * 128 * 128 * 4 + (2 * 16 * 128 + 16 * 128) * 3 * 2)
    assert per_sequence_bytes(config, 9728) == kv + state
    # vLLM 0.33 reported 5.86 GiB for 44.76 such sequences in the probe: within 2 %
    assert per_sequence_bytes(config, 9728) == pytest.approx(5.86 * 2**30 / 44.76, rel=0.02)
    assert kv_cache_bytes(config, 9728, 32) == pytest.approx(
        (kv + state) * 32 * 1.05 + 32 * 1024 * 1024, abs=1
    )
    with pytest.raises(ValueError):
        kv_cache_bytes(config, 9728, 0)


def test_parity_compare() -> None:
    from drawing_extraction.engine.parity import compare, first_sheets

    ref = {"a": {"{": -0.01, "[": -5.0, "x": -9.0}, "b": {"{": -0.5, "}": -1.0}}
    other = {"a": {"{": -0.02, "[": -4.5}, "b": {"}": -0.4, "{": -1.2}}
    result = compare(ref, other)
    assert result["max_abs_error"] == pytest.approx(0.7)
    assert result["missing_tokens"] == 1
    assert result["top1_agreement"] == 0.5
    assert result["rows"][0]["max_abs_error"] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="different sheets"):
        compare(ref, {"a": other["a"]})
    assert first_sheets(["x", "y", "z"], 2) == ["x", "y"]
    with pytest.raises(ValueError):
        first_sheets(["x"], 2)


def test_vllm_engine_against_a_fake_openai_server() -> None:
    import http.server

    from drawing_extraction.engine.parity import top_logprobs_vllm
    from drawing_extraction.engine.serve_bench import VllmEngine

    seen: list[dict[str, Any]] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            pass

        def _reply(self, payload: dict[str, Any]) -> None:
            data = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            self._reply({"version": "0.33.0"})

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            finish = "length" if body["max_tokens"] == 7 else "stop"
            choice: dict[str, Any] = {"message": {"content": "{}"}, "finish_reason": finish}
            if body.get("logprobs"):
                top = [{"token": "{", "logprob": -0.01}, {"token": "[", "logprob": -5.0}]
                choice["logprobs"] = {"content": [{"top_logprobs": top}]}
            self._reply(
                {"choices": [choice], "usage": {"prompt_tokens": 11, "completion_tokens": 3}}
            )

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        engine = VllmEngine(url)
        assert engine.describe()["engine_version"] == {"vllm": "0.33.0"}
        gen = engine.send(b"\x89PNG", "extract")
        assert (gen.text, gen.prompt_tokens, gen.output_tokens, gen.truncated) == (
            "{}",
            11,
            3,
            False,
        )
        assert VllmEngine(url, max_tokens=7).send(b"\x89PNG", "x").truncated
        body = seen[0]
        assert body["temperature"] == 0 and body["max_tokens"] == 4096
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        content = body["messages"][0]["content"]
        assert content[0]["image_url"]["url"].startswith("data:image/png;base64,")
        assert content[1] == {"type": "text", "text": "extract"}
        assert top_logprobs_vllm(url, b"\x89PNG", "x") == {"{": -0.01, "[": -5.0}
        assert seen[-1]["max_tokens"] == 1 and seen[-1]["top_logprobs"] == 20
    finally:
        server.shutdown()
