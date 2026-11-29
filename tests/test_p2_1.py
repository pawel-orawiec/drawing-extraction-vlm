"""Spec P2.1 tools without a GPU: the offline stage benchmark and the trace analysis."""

from __future__ import annotations

import importlib.util
import json
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from drawing_extraction.cli import generate_main
from drawing_extraction.engine import nsys_audit as na
from drawing_extraction.engine.prep_bench import (
    FakePrep,
    PrepBenchError,
    PrepConfig,
    batches,
    run_prep_bench,
)
from drawing_extraction.engine.serve_bench import chat_body

MS = 1_000_000  # ns


@pytest.fixture(scope="module")
def bench(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("bench")
    assert generate_main(["--output", str(root), "--split", "dev", "--seeds", "100000:100003"]) == 0
    return root


def _clock(step: float) -> Iterator[float]:
    t = 0.0
    while True:
        yield t
        t += step


# ---------------------------------------------------------------- prep bench


def test_batches_cycle_through_the_sheets_in_order() -> None:
    assert batches(["a", "b", "c"], 2, 3) == [[0, 1], [2, 0], [1, 2]]
    with pytest.raises(PrepBenchError):
        batches(["a"], 0, 1)


def test_prep_bench_rules(bench: Path, tmp_path: Path) -> None:
    fake = FakePrep({"decode": 0.01})
    with pytest.raises(PrepBenchError, match="rule 1"):
        run_prep_bench(PrepConfig(bench, tmp_path / "a", warmup=19), fake)
    with pytest.raises(PrepBenchError, match="rule 1"):
        run_prep_bench(PrepConfig(bench, tmp_path / "b", timed=199), fake)
    with pytest.raises(PrepBenchError, match="dev only"):
        run_prep_bench(PrepConfig(bench, tmp_path / "c", split="test"), fake)
    (tmp_path / "d").mkdir()
    with pytest.raises(PrepBenchError, match="exists"):
        run_prep_bench(PrepConfig(bench, tmp_path / "d"), fake)


def test_prep_bench_refuses_a_different_prompt(bench: Path, tmp_path: Path) -> None:
    fake = FakePrep({"decode": 0.01}, prompt_tokens=5000)
    config = PrepConfig(bench, tmp_path / "out", expect_prompt_tokens=5552)
    with pytest.raises(PrepBenchError, match=r"not the one P1\.3 served"):
        run_prep_bench(config, fake)


def test_prep_bench_summary_and_files(bench: Path, tmp_path: Path) -> None:
    per_sheet = {"client": 0.001, "decode": 0.01, "tiling": 0.1, "ipc": 0.002, "h2d": 0.003}
    fake = FakePrep(per_sheet, hits_every=50)
    clock = _clock(0.125)  # every iteration: 0.125 s by the harness clock
    out = tmp_path / "out"
    header = run_prep_bench(
        PrepConfig(bench, out, batch=8, expect_prompt_tokens=5552),
        fake,
        provenance={"platform": "test"},
        clock=lambda: next(clock),
    )
    s = header["summary"]
    assert s["timed_iterations"] == 200 and s["sheets_per_iteration"] == 8
    assert s["stages"]["tiling"]["p50"] == pytest.approx(0.8)
    assert s["baseline_s1_s3"]["p50"] == pytest.approx(8 * 0.115)  # S1 + S2 + S3, no client
    assert s["seconds_per_iteration"]["p50"] == pytest.approx(0.125)
    assert s["unstaged_fraction_mean"] == pytest.approx(1 - 8 * 0.116 / 0.125)
    assert s["cache_hits"] == 200 * 8 // 50
    assert s["prompt_tokens"] == [5552]
    rows = [json.loads(line) for line in (out / "iterations.jsonl").read_text().splitlines()]
    assert len(rows) == 220 and rows[0]["phase"] == "warmup" and rows[20]["phase"] == "timed"
    saved = json.loads((out / "run.json").read_text())
    assert saved["platform"] == "test" and saved["batch"] == 8 and saved["split"] == "dev"


def test_chat_body_is_the_request_the_client_sends() -> None:
    body = json.loads(chat_body(b"\x89PNG", "extract", max_tokens=7))
    assert body["max_tokens"] == 7 and body["temperature"] == 0
    assert body["messages"][0]["content"][0]["image_url"]["url"] == "data:image/png;base64,iVBORw=="


# ---------------------------------------------------------------- trace analysis


def _trace_db(path: Path) -> Path:
    """A hand-built export: one thread (pid 7), two requests, known GPU work and ranges.

    Request 1: 0-100 ms (warmup), request 2: 100-200 ms. Ranges in request 2:
    decode 100-110, tiling 110-150, step 150-200 (kernels launched inside it).
    GPU: kernel 20-60 (request 1); kernels 160-180 and 185-195; a copy 150-152.
    Window = request 2: busy 2 + 20 + 10 = 32 ms; gaps 100-150 (50 ms),
    152-160 (8), 180-185 (5), 195-200 (5).
    """
    tid = (7 << 24) | 1
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE StringIds (id INTEGER, value TEXT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INT, end INT, shortName INT,
            globalPid INT, correlationId INT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INT, end INT, globalTid INT,
            correlationId INT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INT, end INT);
        CREATE TABLE NVTX_EVENTS (start INT, end INT, text TEXT, textId INT, globalTid INT);
        """
    )
    con.executemany("INSERT INTO StringIds VALUES (?, ?)", [(1, "gemm"), (2, "VllmEngine.send")])
    pid = 7 << 24
    kernels = [(20, 60, 1, pid, 10), (160, 180, 1, pid, 11), (185, 195, 1, pid, 12)]
    con.executemany(
        "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, ?)",
        [(s * MS, e * MS, n, p, c) for s, e, n, p, c in kernels],
    )
    launches = [(15, 10), (155, 11), (182, 12)]
    con.executemany(
        "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?, ?)",
        [(s * MS, s * MS + 1000, tid, c) for s, c in launches],
    )
    con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?, ?)", (150 * MS, 152 * MS))
    ranges: list[tuple[int, int, Any, Any]] = [
        (0, 100, None, 2),  # name through StringIds
        (100, 200, "VllmEngine.send", None),
        (100, 110, "ImageMediaIO.load_base64", None),
        (110, 150, "BaseRenderer._process_multimodal", None),
        (150, 200, "GPUModelRunner.execute_model", None),
        (300, 310, "Tracer.last", None),  # the trace goes on after request 2: it is complete
    ]
    con.executemany(
        "INSERT INTO NVTX_EVENTS VALUES (?, ?, ?, ?, ?)",
        [(s * MS, e * MS, t, i, tid) for s, e, t, i in ranges],
    )
    con.commit()
    con.close()
    return path


CONFIG: dict[str, Any] = {
    "request": ["VllmEngine\\.send$"],
    "causes": {
        "decode": ["load_base64$"],
        "tiling": ["_process_multimodal$"],
        "framework": ["execute_model$"],
    },
    "stages": {
        "decode": ["load_base64$"],
        "tiling": ["_process_multimodal$"],
        "step": ["execute_model$"],
    },
    "min_gap_ms": 6,
}


def test_interval_helpers() -> None:
    assert na.union([(5, 6), (0, 2), (1, 3), (4, 4)]) == [(0, 3), (5, 6)]
    assert na.gaps([(2, 3), (5, 8)], (0, 7)) == [(0, 2), (3, 5)]
    assert na.overlap([(0, 10)], [(2, 3), (8, 12)]) == 3
    assert na.pid_of((7 << 24) | 5) == 7


def test_audit_busy_gaps_attribution_and_stage_kernels(tmp_path: Path) -> None:
    trace = na.load_trace(_trace_db(tmp_path / "t.sqlite"))
    assert len(trace.kernels) == 3 and trace.kernels[1].launch_start == 155 * MS
    a = na.audit(trace, na.AuditConfig.from_json(CONFIG), skip_requests=1)
    assert a["window_seconds"] == pytest.approx(0.1)
    assert a["gpu_busy_fraction"] == pytest.approx(0.32)
    g = a["gaps"]
    assert g["count"] == 2 and g["seconds"] == pytest.approx(0.058)  # 50 + 8 ms (>= 6 ms)
    assert g["small_gaps_seconds"] == pytest.approx(0.010)
    by = a["attribution"]["seconds_by_cause"]
    assert by["decode"] == pytest.approx(0.010) and by["tiling"] == pytest.approx(0.040)
    assert by["framework"] == pytest.approx(0.008) and by["no request in flight"] == 0
    assert a["attribution"]["attributed_fraction"] == pytest.approx(1.0)
    step = a["stages"]["step"]
    assert step["ranges"] == 1 and step["kernel_seconds_total"] == pytest.approx(0.030)
    assert a["stages"]["decode"]["kernel_seconds_total"] == 0


def test_unattributed_gap_time(tmp_path: Path) -> None:
    trace = na.load_trace(_trace_db(tmp_path / "t.sqlite"))
    config = dict(CONFIG, causes={"decode": ["load_base64$"]})
    att = na.audit(trace, na.AuditConfig.from_json(config), skip_requests=1)["attribution"]
    assert att["unattributed_seconds"] == pytest.approx(0.048)  # tiling 40 + step gap 8
    assert att["attributed_fraction"] == pytest.approx(10 / 58)


def test_closure_at_c1(tmp_path: Path) -> None:
    trace = na.load_trace(_trace_db(tmp_path / "t.sqlite"))
    c = na.closure(trace, na.AuditConfig.from_json(CONFIG), skip_requests=1)
    assert c["requests"] == 1 and c["stage_sum_ratio"]["p50"] == pytest.approx(1.0)
    nested = dict(CONFIG, stages={**CONFIG["stages"], "all": ["send$"]}, closure_stages=["step"])
    c2 = na.closure(trace, na.AuditConfig.from_json(nested), skip_requests=1)
    assert c2["stage_sum_ratio"]["p50"] == pytest.approx(0.5)


def test_ranges_cut_by_the_trace_stop_are_dropped(tmp_path: Path) -> None:
    """nsys closes the ranges still open at `nsys stop`: request 3 ends where the trace ends."""
    db = _trace_db(tmp_path / "t.sqlite")
    con = sqlite3.connect(db)
    tid = (7 << 24) | 1
    con.executemany(
        "INSERT INTO NVTX_EVENTS VALUES (?, ?, ?, ?, ?)",
        [
            (200 * MS, 310 * MS, "VllmEngine.send", None, tid),
            (200 * MS, 310 * MS, "ImageMediaIO.load_base64", None, tid),
        ],
    )
    con.commit()
    con.close()
    trace = na.load_trace(db)
    config = na.AuditConfig.from_json(CONFIG)
    a = na.audit(trace, config, skip_requests=1)
    # request 3 was in flight until the stop: it bounds the window, its duration is not used
    assert a["requests_truncated"] == 1 and a["window_seconds"] == pytest.approx(0.21)
    assert a["requests_in_window"] == 1
    assert a["stages"]["decode"]["ranges"] == 1
    c = na.closure(trace, config, skip_requests=1)
    assert c["requests"] == 1 and c["requests_truncated"] == 1


def test_no_window_left_after_warmup(tmp_path: Path) -> None:
    trace = na.load_trace(_trace_db(tmp_path / "t.sqlite"))
    with pytest.raises(ValueError, match="none left"):
        na.audit(trace, na.AuditConfig.from_json(CONFIG), skip_requests=2)


def test_analyze_script_writes_audit(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location(
        "p2_1_analyze", Path(__file__).parents[1] / "scripts" / "p2_1_analyze.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps(CONFIG))
    out = tmp_path / "out"
    db = _trace_db(tmp_path / "t.sqlite")
    run = tmp_path / "run"
    run.mkdir()
    (run / "run.json").write_text(json.dumps({"platform": "rtx3090_server", "concurrency": 1}))
    args = [str(db), str(out), "--config", str(cfg), "--skip-requests", "1", "--closure"]
    assert module.main([*args, "--run", str(run)]) == 0
    saved = json.loads((out / "audit.json").read_text())
    assert saved["traced_run"]["platform"] == "rtx3090_server"
    assert saved["command"][-1] == str(run) and "git_commit" in saved
    assert saved["audit"]["gpu_busy_fraction"] == pytest.approx(0.32)
    assert saved["closure"]["requests"] == 1 and len(saved["trace_sha256"]) == 64
    assert "GPU busy 32.0%" in (out / "audit.md").read_text()
    assert module.main(args) == 2  # never overwrites


def test_shipped_audit_config_parses() -> None:
    root = Path(__file__).parents[1] / "scripts"
    config = na.AuditConfig.from_json(json.loads((root / "p2_1_audit.json").read_text()))
    assert config.min_gap_ns == MS and set(config.closure_stages or []) <= set(config.stages)
    functions = json.loads((root / "p2_1_functions.json").read_text())
    assert all({"module", "functions"} <= set(entry) for entry in functions)


# ---------------------------------------------------------------- trace window


def test_trace_window_runs_start_and_stop_once(tmp_path: Path) -> None:
    from drawing_extraction.engine.serve_bench import ServeBenchError, TraceWindow, closed_loop

    marks = tmp_path / "marks"
    start = ["sh", "-c", f"echo start >> {marks}"]
    stop = ["sh", "-c", f"echo stop >> {marks}"]
    window = TraceWindow(3, 4, start, stop)
    items = [("a", b"a"), ("b", b"b")]
    from drawing_extraction.baseline.backends import Generation

    def send(png: bytes) -> Generation:
        return Generation(text="{}", prompt_tokens=1, output_tokens=1, truncated=False, seconds=0)

    closed_loop(send, items, concurrency=2, warmup=2, timed=10, on_timed_done=window)
    window.join()
    assert marks.read_text().split() == ["start", "stop"]
    assert [e["event"] for e in window.events] == ["start", "stop"]
    assert all(e["returncode"] == 0 for e in window.events)
    with pytest.raises(ServeBenchError):
        TraceWindow(0, 4, start, stop)
    with pytest.raises(ServeBenchError, match="ends after"):
        TraceWindow(150, 60, start, stop).check(200)


def test_window_at_concurrency_skips_the_capture_edges() -> None:
    reqs = [na.Range("send", s, e, 1) for s, e in [(0, 10), (2, 12), (10, 20), (12, 22), (20, 30)]]
    assert na.request_window(reqs, 0, 1) == (0, 30)
    assert na.request_window(reqs, 0, 2) == (2, 22)  # 2nd start, 2nd-last end
    with pytest.raises(ValueError, match="empty"):
        na.request_window([na.Range("send", 0, 3, 1), na.Range("send", 5, 10, 1)], 0, 2)
    with pytest.raises(ValueError, match="none left"):
        na.request_window(reqs, 4, 2)


def test_shipped_torch_config_parses() -> None:
    root = Path(__file__).parents[1] / "scripts"
    config = na.AuditConfig.from_json(json.loads((root / "p2_1_audit_torch.json").read_text()))
    assert set(config.closure_stages or []) <= set(config.stages)


def test_derived_interval_pairs_each_source_with_the_next_target() -> None:
    rs = [
        na.Range("encode", 0, 10, 1),
        na.Range("add", 30, 31, 2),
        na.Range("encode", 100, 110, 1),
        na.Range("encode", 200, 210, 1),  # its target comes after the next source: none
        na.Range("encode", 300, 305, 1),
        na.Range("add", 320, 321, 2),
    ]
    got = na.derived(rs, {"from": "^encode$", "to": "^add$"})
    assert [(r.start, r.end) for r in got] == [(10, 30), (305, 320)]
    starts = na.derived(rs, {"from": "^encode$", "to": "^add$", "from_edge": "start"})
    assert [(r.start, r.end) for r in starts] == [(0, 30), (300, 320)]
    with pytest.raises(ValueError, match="from_edge"):
        na.derived(rs, {"from": "^encode$", "to": "^add$", "from_edge": "middle"})
    mixed = na.cause_ranges(rs, ["^add$", {"from": "^encode$", "to": "^add$"}])
    assert len(mixed) == 4


def test_closure_stage_kinds(tmp_path: Path) -> None:
    """Request 2 of the hand-built trace: step 150-200 launches kernels 160-180 and 185-195."""
    trace = na.load_trace(_trace_db(tmp_path / "t.sqlite"))
    config = dict(
        CONFIG,
        closure=[
            {"stage": "cpu", "kind": "ranges", "patterns": ["load_base64$", "process_multimodal$"]},
            {"stage": "gpu", "kind": "kernels", "patterns": ["execute_model$"]},
            {"stage": "first", "kind": "kernels", "patterns": ["execute_model$"], "steps": [0, 1]},
            {
                "stage": "rest",
                "kind": "kernels",
                "patterns": ["execute_model$"],
                "steps": [1, None],
            },
            {"stage": "tail", "kind": "tail", "patterns": ["execute_model$"]},
        ],
        fixed_stages=["cpu", "first"],
        fixed_reference_seconds=0.08,
    )
    c = na.closure(trace, na.AuditConfig.from_json(config), skip_requests=1)
    st = {k: v["p50"] for k, v in c["stage_seconds"].items()}
    assert st == pytest.approx(
        {"cpu": 0.05, "gpu": 0.03, "first": 0.03, "rest": 0.0, "tail": 0.005}
    )
    assert c["stage_sum_ratio"]["p50"] == pytest.approx(0.115 / 0.1)
    assert c["fixed_ratio_p50"] == pytest.approx(0.08 / 0.08)
    assert c["range_kernel_seconds"]["first"] == pytest.approx(
        {"min": 0.03, "max": 0.03, "count": 1}
    )
    minus = dict(config, closure=[*config["closure"], {"stage": "x", "kind": "kernels",
                 "patterns": ["execute_model$"], "minus": ["gpu"]}])  # fmt: skip
    assert na.closure(trace, na.AuditConfig.from_json(minus), 1)["stage_seconds"]["x"]["p50"] == 0
    with pytest.raises(ValueError, match="kind"):
        na.ClosureStage.from_json({"stage": "y", "kind": "other", "patterns": []})


def _bench_dir(path: Path, dps: float, seconds: float, answer: str, window: bool) -> Path:
    path.mkdir()
    head: dict[str, Any] = {"concurrency": 1, "split": "dev", "long_side_px": 2560,
                            "prompt_sha256": "x", "warmup_requests": 1,
                            "summary": {"documents_per_second": dps}}  # fmt: skip
    if window:
        head["trace_window"] = {"events": [
            {"event": "start", "start": 0.5, "end": 1.0, "returncode": 0},
            {"event": "stop", "start": 9.0, "end": 9.5, "returncode": 0}]}  # fmt: skip
    (path / "run.json").write_text(json.dumps(head))
    rows = [{"phase": "warmup", "sheet_id": "a", "start": 0.0, "end": 1.0, "seconds": 1.0}]
    rows += [{"phase": "timed", "sheet_id": s, "start": t, "end": t + seconds, "seconds": seconds}
             for s, t in (("a", 2.0), ("b", 4.0), ("a", 9.2))]  # fmt: skip
    (path / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (path / "raw").mkdir()
    (path / "raw" / "a.txt").write_text("{}")
    (path / "raw" / "b.txt").write_text(answer)
    return path


def test_compare_with_untraced_run(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location(
        "p2_1_compare", Path(__file__).parents[1] / "scripts" / "p2_1_compare.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ref = _bench_dir(tmp_path / "ref", 0.50, 1.0, "{}", window=False)
    run = _bench_dir(tmp_path / "run", 0.45, 1.2, "{ }", window=True)
    c = module.compare(run, ref)
    assert c["throughput_ratio"] == pytest.approx(0.9)
    assert c["window_requests_compared"] == 2  # the third ends after the stop command
    assert c["window_latency_ratio_median"] == pytest.approx(1.2)
    assert c["overhead"] == pytest.approx(0.2) and c["overhead_above_limit"]
    assert (c["answers_equal"], c["answers_differ"], c["differing_sheets"]) == (1, 1, ["b"])
    assert c["trace_commands_ok"]
    other = json.loads((ref / "run.json").read_text())
    (ref / "run.json").write_text(json.dumps(dict(other, concurrency=32)))
    with pytest.raises(ValueError, match="like-for-like"):
        module.compare(run, ref)
