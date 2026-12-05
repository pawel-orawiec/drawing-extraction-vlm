"""Closed-loop serving benchmark (spec P1.3, "Concurrency" and "Measurements").

C clients each keep one request outstanding. Requests are numbered in issue
order: the first `warmup` are discarded, the next `timed` are measured, and
clients keep sending uncounted cooldown requests until every timed request
has finished, so every timed request runs at full concurrency.

Clock scope: from the resized PNG bytes in memory to the full answer text,
which includes image decode and the model's processor for every engine. The
PyTorch engine synchronizes CUDA before it hands back an answer; an HTTP
answer only exists after the GPU work, so client-side `perf_counter` is valid.

Any request error aborts the run (rule 1: no silent gaps). A truncated
answer aborts it too, unless `allow_truncated` is set (owner, 2026-12-05,
for the `test` accuracy runs): then it is kept, parsed like any other and
counted. The first timed answer of each sheet is kept and parsed, so the
accuracy of a configuration comes from the same run that gives its speed.
"""

from __future__ import annotations

import base64
import json
import os
import queue
import subprocess
import threading
import time
import urllib.request
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from drawing_extraction.baseline import DEFAULT_PROMPT, HARNESS_VERSION, load_prompt, prompt_sha256
from drawing_extraction.baseline.backends import STOP_TOKENS, BackendError, Generation
from drawing_extraction.baseline.image import resize_long_side
from drawing_extraction.baseline.latency import summarize
from drawing_extraction.baseline.parse import parse_output
from drawing_extraction.evaluate import load_benchmark

MIN_WARMUP = 20
MIN_TIMED = 200


class ServeBenchError(RuntimeError):
    pass


def default_counts(concurrency: int) -> tuple[int, int]:
    """Spec P1.3: max(20, 2C) warmup and max(200, 10C) timed requests."""
    return max(MIN_WARMUP, 2 * concurrency), max(MIN_TIMED, 10 * concurrency)


class Engine(Protocol):
    def describe(self) -> dict[str, Any]: ...

    def send(self, png: bytes, prompt: str) -> Generation:
        """One request; must be safe to call from several threads at once."""
        ...


@dataclass(frozen=True)
class Request:
    index: int
    phase: str  # warmup | timed | cooldown
    sheet_id: str
    start: float
    end: float
    generation: Generation

    def row(self) -> dict[str, Any]:
        g = self.generation
        return {
            "index": self.index,
            "phase": self.phase,
            "sheet_id": self.sheet_id,
            "start": self.start,
            "end": self.end,
            "seconds": self.end - self.start,
            "prompt_tokens": g.prompt_tokens,
            "output_tokens": g.output_tokens,
            "truncated": g.truncated,
            **{k: v for k, v in g.extra.items() if k != "image_grid_thw"},
        }


def closed_loop(
    send: Callable[[bytes], Generation],
    items: Sequence[tuple[str, bytes]],
    *,
    concurrency: int,
    warmup: int,
    timed: int,
    clock: Callable[[], float] = time.perf_counter,
    progress: Callable[[str], None] | None = None,
    on_timed_done: Callable[[int], None] | None = None,
    allow_truncated: bool = False,
) -> list[Request]:
    """Run the closed loop; returns every finished request sorted by index.

    `on_timed_done(n)` is called (outside the lock) each time the n-th timed
    request finishes; P2.1 uses it to start and stop a trace window.
    """
    if concurrency < 1 or not items or timed < 1 or warmup < 0:
        raise ServeBenchError("need concurrency >= 1, items, timed >= 1 and warmup >= 0")
    lock = threading.Lock()
    stop = threading.Event()
    total = warmup + timed
    state = {"next": 0, "timed_done": 0}
    records: list[Request] = []
    errors: list[str] = []

    def worker() -> None:
        while not stop.is_set():
            with lock:
                if state["next"] >= total and state["timed_done"] >= timed:
                    return
                i = state["next"]
                state["next"] += 1
            phase = "warmup" if i < warmup else "timed" if i < total else "cooldown"
            sheet_id, png = items[i % len(items)]
            start = clock()
            try:
                generation = send(png)
            except Exception as exc:  # any failure aborts the whole run
                errors.append(f"request {i} ({sheet_id}): {exc}")
                stop.set()
                return
            end = clock()
            if generation.truncated and not allow_truncated:
                errors.append(f"request {i} ({sheet_id}): answer truncated")
                stop.set()
                return
            with lock:
                records.append(Request(i, phase, sheet_id, start, end, generation))
                if phase == "timed":
                    state["timed_done"] += 1
                    done = state["timed_done"]
                else:
                    done = -1
            if progress and done > 0 and done % 10 == 0:
                progress(f"timed {done}/{timed}")
            if on_timed_done and done > 0:
                on_timed_done(done)

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise ServeBenchError(f"run aborted: {errors[0]}")
    return sorted(records, key=lambda r: r.index)


def summarize_run(records: Sequence[Request]) -> dict[str, Any]:
    timed = [r for r in records if r.phase == "timed"]
    if not timed:
        raise ServeBenchError("no timed requests")
    window = max(r.end for r in timed) - min(r.start for r in timed)
    outputs = [float(r.generation.output_tokens or 0) for r in timed]
    per_token = [
        (r.end - r.start) / r.generation.output_tokens * 1000
        for r in timed
        if r.generation.output_tokens
    ]
    return {
        "timed_requests": len(timed),
        "window_seconds": window,
        "documents_per_second": len(timed) / window,
        "output_tokens_per_second": sum(outputs) / window,
        "seconds_per_request": summarize([r.end - r.start for r in timed]),
        "ms_per_output_token": summarize(per_token),
        "output_tokens": summarize(outputs),
        "truncated": sum(r.generation.truncated for r in timed),
    }


def first_timed_answers(records: Sequence[Request], sheet_ids: Sequence[str]) -> dict[str, str]:
    """Text of the first timed answer per sheet; every sheet must be covered."""
    answers: dict[str, str] = {}
    for r in records:
        if r.phase == "timed" and r.sheet_id not in answers:
            answers[r.sheet_id] = r.generation.text
    missing = [s for s in sheet_ids if s not in answers]
    if missing:
        raise ServeBenchError(f"{len(missing)} sheets have no timed answer, e.g. {missing[0]}")
    return answers


def truncated_first_answers(records: Sequence[Request]) -> list[str]:
    """Sheets whose scored (first timed) answer was cut off at the token limit."""
    seen: set[str] = set()
    cut: list[str] = []
    for r in records:
        if r.phase == "timed" and r.sheet_id not in seen:
            seen.add(r.sheet_id)
            if r.generation.truncated:
                cut.append(r.sheet_id)
    return sorted(cut)


# --- GPU memory -----------------------------------------------------------------


def process_tree(root: int, proc: Path = Path("/proc")) -> set[int]:
    """`root` and all its descendants (Linux /proc)."""
    children: dict[int, list[int]] = {}
    for stat in proc.glob("[0-9]*/stat"):
        try:
            text = stat.read_text()
        except OSError:
            continue
        # pid (comm) state ppid ...; comm may contain spaces, so split after ')'.
        pid = int(text.split(" ", 1)[0])
        ppid = int(text.rsplit(")", 1)[1].split()[1])
        children.setdefault(ppid, []).append(pid)
    tree, todo = {root}, [root]
    while todo:
        for child in children.get(todo.pop(), []):
            if child not in tree:
                tree.add(child)
                todo.append(child)
    return tree


def parse_compute_apps(text: str) -> dict[int, int]:
    """`nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits`."""
    used: dict[int, int] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        pid, mib = (part.strip() for part in line.split(","))
        used[int(pid)] = used.get(int(pid), 0) + int(mib)
    return used


def query_compute_apps() -> dict[int, int]:
    proc = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    )
    return parse_compute_apps(proc.stdout)


@dataclass
class VramSampler:
    """Samples the GPU memory of one process tree every `interval` seconds in a thread."""

    root_pid: int
    interval: float = 0.1
    query: Callable[[], dict[int, int]] = query_compute_apps
    tree: Callable[[int], set[int]] = process_tree
    samples: list[dict[str, Any]] = field(default_factory=list)
    others: set[int] = field(default_factory=set)  # GPU processes outside the tree
    _stop: threading.Event = field(default_factory=threading.Event)
    _thread: threading.Thread | None = None

    def sample(self) -> None:
        used = self.query()
        pids = self.tree(self.root_pid)
        self.others |= {p for p in used if p not in pids}
        mine = {p: m for p, m in used.items() if p in pids}
        self.samples.append({"t": time.perf_counter(), "mib": sum(mine.values()), "pids": mine})

    def start(self) -> None:
        def loop() -> None:
            while not self._stop.is_set():
                self.sample()
                self._stop.wait(self.interval)

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()

    def peak_between(self, start: float, end: float) -> int:
        inside = [s["mib"] for s in self.samples if start <= s["t"] <= end]
        if not inside:
            raise ServeBenchError("no GPU memory sample inside the timed window")
        return int(max(inside))


# --- engines -----------------------------------------------------------------


def chat_body(png: bytes, prompt: str, model: str = "student", max_tokens: int = 4096) -> bytes:
    """The OpenAI chat request the benchmark sends (also timed as stage S0 in P2.1)."""
    image = "data:image/png;base64," + base64.b64encode(png).decode()
    body = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    return json.dumps(body).encode()


@dataclass
class VllmEngine:
    """A running vLLM OpenAI-compatible server (started by scripts/p1_3_serve.sh)."""

    url: str
    model: str = "student"
    max_tokens: int = 4096
    timeout: float = 1800.0
    server_info: dict[str, Any] = field(default_factory=dict)

    def describe(self) -> dict[str, Any]:
        with urllib.request.urlopen(self.url + "/version", timeout=30) as resp:
            version = json.load(resp).get("version")
        return {
            "engine": "vllm",
            "engine_version": {"vllm": version},
            "served_model": self.model,
            "options": {"temperature": 0, "max_tokens": self.max_tokens},
            "chat_template_kwargs": {"enable_thinking": False},
            "server": self.server_info,
        }

    def send(self, png: bytes, prompt: str) -> Generation:
        request = urllib.request.Request(
            self.url + "/v1/chat/completions",
            data=chat_body(png, prompt, self.model, self.max_tokens),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as resp:
            answer = json.load(resp)
        choice = answer["choices"][0]
        return Generation(
            text=choice["message"]["content"] or "",
            prompt_tokens=answer["usage"]["prompt_tokens"],
            output_tokens=answer["usage"]["completion_tokens"],
            truncated=choice["finish_reason"] == "length",
            seconds=0.0,  # timed by the closed loop
            extra={"finish_reason": choice["finish_reason"]},
        )


class BatchBackend(Protocol):
    def describe(self) -> dict[str, Any]: ...

    def generate_batch(self, pngs: Sequence[bytes], prompt: str) -> list[Generation]: ...


@dataclass
class TorchBatchEngine:
    """E0: requests queue up and one GPU thread runs them in static batches.

    A batch starts with the first waiting request and gathers more until it
    has `max_batch` or no new request arrived for `gather` seconds (closed-loop
    clients resubmit within milliseconds; without the wait, batches split
    forever). A batch ends when its longest answer ends (batched `generate`).
    """

    backend: BatchBackend
    max_batch: int
    gather: float = 0.02
    _queue: queue.Queue[tuple[bytes, str, Future[Generation]]] = field(default_factory=queue.Queue)
    _thread: threading.Thread | None = None
    batch_sizes: list[int] = field(default_factory=list)

    def describe(self) -> dict[str, Any]:
        return {
            **self.backend.describe(),
            "batching": "static; gather waiting requests up to max_batch, "
            "closing after `gather_seconds` without a new one",
            "max_batch": self.max_batch,
            "gather_seconds": self.gather,
            "stop_tokens": list(STOP_TOKENS),
        }

    def _loop(self) -> None:
        while True:
            batch = [self._queue.get()]
            while len(batch) < self.max_batch:
                try:
                    batch.append(self._queue.get(timeout=self.gather))
                except queue.Empty:
                    break
            prompts = {p for _, p, _ in batch}
            self.batch_sizes.append(len(batch))
            try:
                if len(prompts) != 1:
                    raise BackendError("one batch needs one prompt")
                outs = self.backend.generate_batch([png for png, _, _ in batch], batch[0][1])
            except Exception as exc:
                for _, _, fut in batch:
                    fut.set_exception(exc)
                continue
            for (_, _, fut), out in zip(batch, outs, strict=True):
                fut.set_result(out)

    def send(self, png: bytes, prompt: str) -> Generation:
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        fut: Future[Generation] = Future()
        self._queue.put((png, prompt, fut))
        return fut.result()


# --- the run -----------------------------------------------------------------


@dataclass(frozen=True)
class BenchConfig:
    benchmark: Path
    split: str
    long_side: int
    concurrency: int
    output: Path  # directory to create
    prompt: str = DEFAULT_PROMPT
    warmup: int | None = None  # default from the spec
    timed: int | None = None
    allow_test: bool = False
    trace: TraceWindow | None = None
    allow_truncated: bool = False  # spec P1.3, failure behaviour (owner, 2026-12-05)


@dataclass
class TraceWindow:
    """P2.1: run `start` after `after` timed requests and `stop` after `after + count`.

    The commands (for example `nsys start/stop --session ...`) run in their own
    thread, so no request waits for them; their times are recorded.
    """

    after: int
    count: int
    start: Sequence[str]
    stop: Sequence[str]
    clock: Callable[[], float] = time.perf_counter
    events: list[dict[str, Any]] = field(default_factory=list)
    _threads: list[threading.Thread] = field(default_factory=list)
    _started: threading.Event = field(default_factory=threading.Event)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        if self.after < 1 or self.count < 1:
            raise ServeBenchError("trace window needs after >= 1 and count >= 1")

    def _run(self, which: str, cmd: Sequence[str]) -> None:
        if which == "stop":
            self._started.wait()  # the stop never overtakes the start
        t0 = self.clock()
        proc = subprocess.run(list(cmd), capture_output=True, text=True, check=False)
        self.events.append(
            {
                "event": which,
                "start": t0,
                "end": self.clock(),
                "returncode": proc.returncode,
                "command": list(cmd),
                "stderr": proc.stderr[-500:],
            }
        )
        if which == "start":
            self._started.set()

    def __call__(self, done: int) -> None:
        if done == self.after:
            which, cmd = "start", self.start
        elif done == self.after + self.count:
            which, cmd = "stop", self.stop
        else:
            return
        t = threading.Thread(target=self._run, args=(which, cmd))
        with self._lock:
            self._threads.append(t)
        t.start()

    def join(self) -> None:
        with self._lock:
            threads = list(self._threads)
        for t in threads:
            t.join()

    def check(self, timed: int) -> None:
        if self.after + self.count > timed:
            raise ServeBenchError("the trace window ends after the timed phase")


def run_bench(
    config: BenchConfig,
    engine: Engine,
    vram_pid: int,
    provenance: dict[str, Any] | None = None,
    progress: Callable[[str], None] | None = None,
    sampler: VramSampler | None = None,
) -> dict[str, Any]:
    if config.split == "test" and not config.allow_test:
        raise ServeBenchError("refusing to run on test without --allow-test (spec P1.3)")
    default_warmup, default_timed = default_counts(config.concurrency)
    warmup = default_warmup if config.warmup is None else config.warmup
    timed = default_timed if config.timed is None else config.timed
    if config.trace:
        config.trace.check(timed)
    if warmup < MIN_WARMUP or timed < MIN_TIMED:
        raise ServeBenchError(
            f"rule 1 needs >= {MIN_WARMUP} warmup and >= {MIN_TIMED} timed requests"
        )
    out = config.output
    if out.exists():
        raise ServeBenchError(f"{out} exists; results are never overwritten")
    benchmark = load_benchmark(config.benchmark, split=config.split)
    sheet_ids = [s.sheet_id for s in benchmark.sheets]
    if not sheet_ids:
        raise ServeBenchError(f"no {config.split!r} sheets in {config.benchmark}")
    prompt = load_prompt(config.prompt)
    items = [
        (
            sid,
            resize_long_side(
                (config.benchmark / "sheets" / sid / "sheet.png").read_bytes(), config.long_side
            ),
        )
        for sid in sheet_ids
    ]
    described = engine.describe()
    sampler = sampler or VramSampler(vram_pid)
    sampler.sample()  # fails early if nvidia-smi does not work
    sampler.start()
    try:
        records = closed_loop(
            lambda png: engine.send(png, prompt),
            items,
            concurrency=config.concurrency,
            warmup=warmup,
            timed=timed,
            progress=progress,
            on_timed_done=config.trace,
            allow_truncated=config.allow_truncated,
        )
    finally:
        sampler.stop()
        if config.trace:
            config.trace.join()
    summary = summarize_run(records)
    timed_records = [r for r in records if r.phase == "timed"]
    start = min(r.start for r in timed_records)
    end = max(r.end for r in timed_records)
    summary["peak_vram_mib"] = sampler.peak_between(start, end)
    summary["vram_scope"] = (
        "nvidia-smi compute-app memory of the engine process tree, CUDA context "
        f"included, sampled every {sampler.interval} s inside the timed window"
    )
    summary["other_gpu_processes"] = sorted(sampler.others)
    answers = first_timed_answers(records, sheet_ids)
    summary["truncated_sheets"] = truncated_first_answers(records)
    summary["truncated_scored_answers"] = len(summary["truncated_sheets"])

    (out / "raw").mkdir(parents=True)
    (out / "predictions").mkdir()
    invalid = 0
    for sid, text in answers.items():
        (out / "raw" / f"{sid}.txt").write_text(text)
        parsed = parse_output(text)
        if parsed.record is None:
            invalid += 1
        else:
            (out / "predictions" / f"{sid}.json").write_text(
                json.dumps(parsed.record, indent=2, ensure_ascii=False) + "\n"
            )
    summary["unparseable_answers"] = invalid
    if isinstance(engine, TorchBatchEngine):
        summary["batch_sizes"] = summarize([float(b) for b in engine.batch_sizes])

    header = {
        "harness_version": HARNESS_VERSION,
        "kind": "serve_bench",
        "scope": "closed loop; clock from resized PNG bytes to full answer text "
        "(image decode and processor included); first timed answer per sheet scored",
        "benchmark": str(config.benchmark),
        "benchmark_version": benchmark.benchmark_version,
        "benchmark_info": json.loads((config.benchmark / "benchmark.json").read_text()),
        "split": config.split,
        "long_side_px": config.long_side,
        "prompt": config.prompt,
        "prompt_sha256": prompt_sha256(prompt),
        "concurrency": config.concurrency,
        "warmup_requests": warmup,
        "timed_requests": timed,
        "engine": described,
        "client_pid": os.getpid(),
        **(provenance or {}),
        "summary": summary,
    }
    if config.trace:
        header["trace_window"] = {
            "after_timed": config.trace.after,
            "timed_requests": config.trace.count,
            "events": config.trace.events,
        }
        if any(e["returncode"] != 0 for e in config.trace.events):
            summary["trace_command_failed"] = True
    (out / "run.json").write_text(json.dumps(header, indent=2, ensure_ascii=False) + "\n")
    with (out / "requests.jsonl").open("w") as f:
        for r in records:
            f.write(json.dumps(r.row(), ensure_ascii=False) + "\n")
    with (out / "vram.jsonl").open("w") as f:
        for s in sampler.samples:
            f.write(json.dumps(s) + "\n")
    return header
