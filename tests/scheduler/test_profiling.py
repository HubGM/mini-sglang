from __future__ import annotations

import gc
import json
import weakref
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from minisgl.core import Batch, Req, SamplingParams
from minisgl.message import ResetSchedulerMetricsBackendMsg
from minisgl.scheduler import profiling
from minisgl.scheduler.profiling import MAX_STEP_RECORDS, ScheduleTiming, StepProfiler
from minisgl.scheduler.scheduler import ForwardInput, Scheduler


def forbidden(*args, **kwargs):
    raise AssertionError("Unexpected profiling or CUDA synchronization call")


def test_aggregate_export_is_host_readable(tmp_path):
    path = tmp_path / "steps.json"
    profiling._atomic_write(path, lambda temporary: Path(temporary).write_text("{}"))
    assert path.stat().st_mode & 0o777 == 0o644


class Clock:
    def __init__(self):
        self.now = 1_000_000_000

    def __call__(self):
        return self.now

    def advance(self, ms):
        self.now += int(ms * 1_000_000)


class FakeEvent:
    def __init__(self, runtime, index):
        self.runtime = runtime
        self.index = index
        self.ready = False
        self.stream = None

    def record(self, stream):
        self.runtime.log.append(("record", self.index))
        if self.runtime.fail == f"record_{self.index % 2}":
            raise RuntimeError("private exception contents")
        self.stream = stream

    def query(self):
        self.runtime.log.append(("query", self.index))
        if self.runtime.fail == "query":
            raise RuntimeError("private exception contents")
        return self.ready

    def elapsed_time(self, end):
        assert end.ready
        assert self.stream is end.stream
        self.runtime.log.append(("elapsed", self.index, end.index))
        if self.runtime.fail == "elapsed":
            raise RuntimeError("private exception contents")
        return 7.25

    synchronize = forbidden


class FakeRange:
    def __init__(self, runtime, name):
        self.runtime = runtime
        self.name = name

    def __enter__(self):
        self.runtime.log.append(("range_enter", self.name))
        if self.runtime.fail == "range_enter":
            raise RuntimeError("private exception contents")

    def __exit__(self, *args):
        self.runtime.log.append(("range_exit", self.name))
        if self.runtime.fail == "range_exit":
            raise RuntimeError("private exception contents")


class FakeTrace:
    def __init__(self, runtime):
        self.runtime = runtime
        self.starts = self.stops = self.exports = 0
        self.active = False
        self.metadata = {}

    def start(self):
        self.starts += 1
        self.active = True
        if self.runtime.fail == "trace_start":
            raise RuntimeError("private exception contents")

    def stop(self):
        self.stops += 1
        self.active = False
        if self.runtime.fail == "trace_stop":
            raise RuntimeError("private exception contents")

    def add_metadata_json(self, key, value):
        self.metadata[key] = json.loads(value)

    def export_chrome_trace(self, path):
        assert not self.active
        self.exports += 1
        # Fake a partial export to check that it never replaces an existing file.
        with open(path, "w", encoding="utf-8") as output:
            output.write('{"traceEvents": []}')
        if self.runtime.fail == "trace_export":
            raise OSError("private exception contents")


class FakeTorch:
    def __init__(self):
        self.log = []
        self.events = []
        self.traces = []
        self.options = []
        self.fail = None
        self.cuda = SimpleNamespace(
            Event=self.event,
            synchronize=forbidden,
            is_available=forbidden,
            current_stream=forbidden,
        )
        self.profiler = SimpleNamespace(
            record_function=lambda name: FakeRange(self, name),
            profile=self.profile,
            ProfilerActivity=SimpleNamespace(CPU="CPU", CUDA="CUDA"),
        )

    def event(self, *, enable_timing):
        assert enable_timing is True
        if self.fail == "event_create":
            raise RuntimeError("private exception contents")
        event = FakeEvent(self, len(self.events))
        self.events.append(event)
        return event

    def profile(self, **kwargs):
        self.options.append(kwargs)
        trace = FakeTrace(self)
        self.traces.append(trace)
        return trace


@pytest.fixture
def harness(tmp_path):
    runtime = FakeTorch()
    clock = Clock()
    profile = StepProfiler(
        str(tmp_path / "steps.json"),
        torch_module=runtime,
        clock_ns=clock,
        wall_clock_ns=lambda: 9_000_000_000,
    )
    return profile, runtime, clock


@dataclass
class PrivateReq:
    uid: int
    extend_len: int
    prompt: str = "private-prompt-do-not-export"
    token_ids: tuple = (99112233,)


def make_input(phase="prefill", lengths=(5, 3)):
    batch = Batch(reqs=[PrivateReq(12345678 + i, n) for i, n in enumerate(lengths)], phase=phase)
    return ForwardInput(
        batch=batch,
        sample_args=None,
        load_indices=None,
        write_indices=None,
        prefill_tokens=sum(lengths) if batch.is_prefill else 0,
        decode_tokens=len(lengths) if batch.is_decode else 0,
    )


def schedule(profile, clock, forward_input=None, step_id=1):
    if forward_input is None:
        forward_input = make_input()
    with profile.schedule() as timing:
        clock.advance(2)
    span = profile.record_step(step_id, forward_input, timing)
    forward_input.profile_span = span
    return forward_input, span


def forward(profile, clock, span, stream=None):
    dispatch_ns = clock()
    clock.advance(1)
    with profile.forward(span, stream or object(), dispatch_ns):
        clock.advance(3)


def observe(profile, clock, span):
    with profile.result_sync(span):
        clock.advance(4)
    profile.observe()


def test_environment_is_only_gate_and_trace_alone_is_noop(monkeypatch):
    monkeypatch.delenv("MINISGL_STEP_PROFILE_PATH", raising=False)
    monkeypatch.setenv("MINISGL_TORCH_TRACE_PATH", "/unused/trace.json")
    monkeypatch.setattr(StepProfiler, "__init__", forbidden)
    monkeypatch.setattr(torch.cuda, "Event", forbidden)
    monkeypatch.setattr(torch.profiler, "profile", forbidden)
    monkeypatch.setattr(torch.profiler, "record_function", forbidden)
    assert StepProfiler.from_env() is None
    monkeypatch.setenv("MINISGL_STEP_PROFILE_PATH", "")
    assert StepProfiler.from_env() is None
    monkeypatch.setenv("MINISGL_STEP_PROFILE_PATH", "/unused/steps.json")
    assert StepProfiler.from_env(rank=1) is None


def test_environment_paths_are_used_without_starting_capture(monkeypatch, tmp_path):
    monkeypatch.setenv("MINISGL_STEP_PROFILE_PATH", str(tmp_path / "steps.json"))
    monkeypatch.setenv("MINISGL_TORCH_TRACE_PATH", str(tmp_path / "trace.json"))
    monkeypatch.setattr(torch.cuda, "Event", forbidden)
    monkeypatch.setattr(torch.profiler, "profile", forbidden)
    profile = StepProfiler.from_env()
    assert profile.path == tmp_path / "steps.json"
    assert profile.trace_path == tmp_path / "trace.json"
    profile.close()
    assert not profile.trace_path.exists()


def test_forward_events_require_copy_observation_and_end_readiness(harness):
    profile, runtime, clock = harness
    _, span = schedule(profile, clock)
    stream = object()
    forward(profile, clock, span, stream)
    assert all(event.stream is stream for event in runtime.events)
    assert span.record.chunk_count == 2
    assert span.record.chunk_tokens_sum == 8
    assert span.record.chunk_tokens_min == 3
    assert span.record.chunk_tokens_max == 5

    # Even a ready end event must not be read before the existing copy wait.
    runtime.events[-1].ready = True
    profile.observe()
    assert not any(item[0] in ("query", "elapsed") for item in runtime.log)
    runtime.events[-1].ready = False
    observe(profile, clock, span)
    assert span.record.gpu_forward_ms is None
    assert span.record.gpu_timing_status == "pending"
    assert len(profile._pending) == 1

    runtime.events[-1].ready = True
    profile.observe()
    assert span.record.gpu_forward_ms == 7.25
    assert span.record.gpu_timing_status == "ready"
    assert span.start_event is span.end_event is None
    assert not profile._pending
    assert span.record.schedule_start_ms == 0
    assert span.record.schedule_end_ms == 2
    assert span.record.cpu_schedule_ms == 2
    assert span.record.dispatch_ms == 2
    assert span.record.forward_start_ms == 3
    assert span.record.forward_end_ms == 6
    assert span.record.result_sync_start_ms == 6
    assert span.record.observed_ms == 10
    assert span.record.host_dispatch_to_observe_ms == 8
    assert span.record.result_sync_wait_ms == 4
    assert [item[1] for item in runtime.log if item[0] == "range_enter"] == [
        "minisgl.schedule", "minisgl.forward", "minisgl.result_sync"
    ]


def test_overlap_late_event_is_resolved_after_later_observation(harness):
    profile, runtime, clock = harness
    _, first = schedule(profile, clock, step_id=1)
    forward(profile, clock, first)
    _, second = schedule(profile, clock, make_input("decode", (1,)), step_id=2)
    forward(profile, clock, second)
    observe(profile, clock, first)
    assert first.record.gpu_forward_ms is None
    assert second.record.decode_tokens == 1
    assert second.record.chunk_count == 0
    for event in runtime.events:
        event.ready = True
    observe(profile, clock, second)
    assert first.record.gpu_forward_ms == second.record.gpu_forward_ms == 7.25
    assert not profile._pending


def test_record_and_event_storage_hard_limit_and_release(harness):
    profile, runtime, clock = harness
    profile.max_records = 3
    spans = []
    for step_id in range(9):
        _, span = schedule(profile, clock, step_id=step_id)
        forward(profile, clock, span)
        observe(profile, clock, span)
        if span is not None:
            spans.append(span)
    assert len(profile.records) == len(profile._pending) == 3
    assert len(runtime.events) == 6
    assert profile.dropped_steps == 6
    # Direct record_step callers cannot bypass the limit with an old timing object.
    assert profile.record_step(99, make_input(), ScheduleTiming()) is None
    references = [weakref.ref(event) for event in runtime.events]
    runtime.events.clear()
    profile.close()
    gc.collect()
    assert not profile._pending
    assert all(reference() is None for reference in references)
    assert all(span.start_event is span.end_event is None for span in spans)
    assert all(record.gpu_timing_status == "not_ready" for record in profile.records)
    profile.close()
    assert profile.record_step(100, make_input(), ScheduleTiming()) is None


def test_configured_limits_cannot_exceed_hard_caps(tmp_path):
    profile = StepProfiler(
        str(tmp_path / "steps.json"), max_records=1_000_000,
        trace_step_limit=1_000_000, torch_module=FakeTorch(),
    )
    assert profile.max_records == MAX_STEP_RECORDS == 10_000
    assert profile.trace_step_limit == 256


def test_snapshot_contains_only_fixed_schema_aggregates_and_no_requests(harness):
    profile, runtime, clock = harness
    forward_input = make_input()
    request_refs = [weakref.ref(req) for req in forward_input.batch.reqs]
    _, span = schedule(profile, clock, forward_input)
    forward(profile, clock, span)
    runtime.events[-1].ready = True
    observe(profile, clock, span)
    del forward_input, _
    gc.collect()
    assert all(reference() is None for reference in request_refs)
    profile.close()
    raw = profile.path.read_text()
    assert all(secret not in raw for secret in (
        "private-prompt", "12345678", "99112233", '"uid"', '"token_ids"', '"prompt"'
    ))
    payload = json.loads(raw)
    assert payload["schema_version"] == 1
    assert payload["epoch_monotonic_ns"] == 1_000_000_000
    assert payload["epoch_unix_ns"] == 9_000_000_000
    assert payload["timestamp_unit"] == "ms_relative_to_epoch_monotonic_ns"
    assert len(payload["records"]) == 1
    assert all(not isinstance(value, (dict, list)) for value in payload["records"][0].values())
    assert set(payload["records"][0]) == set(profiling.StepRecord.__dataclass_fields__)


def test_reset_discards_warmup_and_stale_inflight_events(harness):
    profile, runtime, clock = harness
    profile.trace_path = profile.path.with_name("trace.json")
    _, old = schedule(profile, clock)
    forward(profile, clock, old)
    assert not runtime.traces
    profile.on_metrics_reset()
    assert old.start_event is old.end_event is None
    assert not profile.records and not profile._pending
    assert runtime.traces[0].starts == 1
    assert profile.epoch_monotonic_ns == clock()
    assert runtime.traces[0].metadata["minisgl_step_profile"] == profile._epoch()
    assert runtime.options == [{
        "activities": ["CPU", "CUDA"], "record_shapes": False, "profile_memory": False,
        "with_stack": False, "with_flops": False, "with_modules": False,
    }]
    observe(profile, clock, old)
    assert not any(item[0] in ("query", "elapsed") for item in runtime.log)
    profile.idle()
    assert runtime.traces[0].active  # Empty polls before the workload do not end capture.
    epoch = profile.epoch_monotonic_ns
    profile.on_metrics_reset()
    assert len(runtime.traces) == 1
    assert profile.epoch_monotonic_ns == epoch
    profile.close()
    assert runtime.traces[0].stops == runtime.traces[0].exports == 1


@pytest.mark.parametrize("overlap", [False, True])
def test_trace_stops_at_dispatch_bound_and_exports_once(harness, overlap):
    profile, runtime, clock = harness
    profile.trace_path = profile.path.with_name("trace.json")
    profile.trace_step_limit = 2
    profile.on_metrics_reset()
    previous = None
    for step_id in range(1, 8):
        _, span = schedule(profile, clock, step_id=step_id)
        forward(profile, clock, span)
        runtime.events[-1].ready = True
        observe(profile, clock, previous if overlap else span)
        previous = span
    observe(profile, clock, previous)
    assert profile.trace_steps == 2
    assert profile.trace_status == "stopped"
    assert profile.trace_stop_reason == "step_limit"
    assert runtime.traces[0].stops == 1
    assert runtime.traces[0].exports == 0
    assert not profile.trace_path.exists()
    profile.close()
    profile.close()
    assert runtime.traces[0].exports == 1
    assert profile.trace_path.exists()
    assert profile._trace is None
    assert len(profile.records) == 7


def test_idle_stops_trace_only_after_work_and_does_not_restart(harness):
    profile, runtime, clock = harness
    profile.trace_path = profile.path.with_name("trace.json")
    profile.on_metrics_reset()
    profile.idle()
    assert runtime.traces[0].stops == 0
    _, span = schedule(profile, clock)
    forward(profile, clock, span)
    observe(profile, clock, span)
    profile.idle()
    profile.idle()
    profile.on_metrics_reset()
    assert runtime.traces[0].stops == 1
    assert len(runtime.traces) == 1
    assert profile.trace_stop_reason == "idle"
    profile.close()


def test_empty_polls_after_reset_still_have_bounded_trace(harness):
    profile, runtime, clock = harness
    profile.trace_path = profile.path.with_name("trace.json")
    profile.trace_step_limit = 3
    profile.on_metrics_reset()
    for _ in range(20):
        profile.idle()
        with profile.schedule():
            clock.advance(1)
    assert profile.trace_schedule_steps == 3
    assert profile.trace_steps == 0
    assert profile.trace_stop_reason == "schedule_limit"
    assert runtime.traces[0].stops == 1
    assert not profile.records
    profile.close()


def test_unobserved_forwards_cannot_exceed_trace_bound(harness):
    profile, runtime, clock = harness
    profile.trace_path = profile.path.with_name("trace.json")
    profile.trace_step_limit = 2
    profile.on_metrics_reset()
    for _ in range(9):
        forward(profile, clock, None)
    assert profile.trace_steps == 2
    assert profile.trace_stop_reason == "step_limit"
    assert runtime.traces[0].stops == 1
    profile.close()


@pytest.mark.parametrize("failure", [
    "event_create", "record_0", "record_1", "query", "elapsed", "range_enter", "range_exit",
])
def test_instrumentation_failures_do_not_break_serving_or_leak(harness, failure, caplog):
    profile, runtime, clock = harness
    runtime.fail = failure
    _, span = schedule(profile, clock)
    forward(profile, clock, span)
    for event in runtime.events:
        event.ready = True
    observe(profile, clock, span)
    profile.close()
    assert profile.path.exists()
    assert profile.errors
    assert span.start_event is span.end_event is None
    assert not profile._pending
    assert "private exception contents" not in caplog.text + profile.path.read_text()


@pytest.mark.parametrize("failure", ["trace_start", "trace_stop", "trace_export"])
def test_trace_failures_keep_step_output_and_existing_trace(harness, failure, caplog):
    profile, runtime, clock = harness
    profile.trace_path = profile.path.with_name("trace.json")
    profile.trace_path.write_text("previous trace")
    runtime.fail = failure
    profile.on_metrics_reset()
    profile.close()
    assert profile.path.exists()
    assert profile.trace_path.read_text() == "previous trace"
    assert profile.trace_status == "error"
    assert profile._trace is None
    assert not runtime.traces[0].active
    assert not list(profile.path.parent.glob(".*.tmp"))
    assert "private exception contents" not in caplog.text + profile.path.read_text()


def test_forward_exception_is_not_masked_or_synchronized(harness):
    profile, runtime, clock = harness
    _, span = schedule(profile, clock)
    original = ValueError("original forward error")
    with pytest.raises(ValueError) as caught:
        with profile.forward(span, object(), clock()):
            raise original
    assert caught.value is original
    assert span.record.status == "forward_error"
    assert not profile._pending
    assert span.start_event is span.end_event is None
    profile.close(reason="exception")
    assert not any(item[0] in ("query", "elapsed") for item in runtime.log)


def test_failed_copy_sync_never_allows_event_read(harness):
    profile, runtime, clock = harness
    _, span = schedule(profile, clock)
    forward(profile, clock, span)
    runtime.events[-1].ready = True
    with pytest.raises(RuntimeError, match="copy failed"):
        with profile.result_sync(span):
            raise RuntimeError("copy failed")
    profile.close(reason="exception")
    assert span.record.status == "sync_error"
    assert span.record.gpu_timing_status == "unobserved"
    assert span.record.observed_ms is None
    assert not any(item[0] in ("query", "elapsed") for item in runtime.log)


def test_atomic_step_export_failure_preserves_previous_output(harness, monkeypatch):
    profile, runtime, clock = harness
    profile.path.write_text("previous steps")

    def fail_replace(*args):
        raise OSError("replace failed")

    monkeypatch.setattr(profiling.os, "replace", fail_replace)
    profile.close()
    assert profile.path.read_text() == "previous steps"
    assert not list(profile.path.parent.glob(".*.tmp"))
    assert profile.errors["step_export"] == 1


def test_unwritable_parent_is_nonfatal(harness):
    profile, runtime, clock = harness
    profile.path.write_text("not a directory")
    profile.path = profile.path / "steps.json"
    profile.close()
    assert profile.errors["step_export"] == 1


def test_same_output_paths_do_not_overwrite_trace_with_steps(harness):
    profile, runtime, clock = harness
    profile = StepProfiler(str(profile.path), trace_path=str(profile.path), torch_module=runtime)
    profile.on_metrics_reset()
    assert not runtime.traces
    profile.close()
    assert json.loads(profile.path.read_text())["errors"] == {"trace_path_collision": 1}


class CopyDone:
    def __init__(self, runtime, clock):
        self.runtime = runtime
        self.clock = clock
        self.waits = 0

    def synchronize(self):
        self.waits += 1
        self.runtime.log.append(("copy_sync",))
        self.clock.advance(4)


def make_scheduler(profile, runtime, clock):
    scheduler = Scheduler.__new__(Scheduler)
    scheduler._step_profiler = profile
    scheduler._selected_reqs = {}
    scheduler._inflight_reqs = {}
    scheduler._cancelled_uids = set()
    scheduler._released_uids = set()
    scheduler.finished_reqs = set()
    scheduler.lifecycle_registry = SimpleNamespace(get=lambda uid: None)
    scheduler.decode_manager = SimpleNamespace(runnable=True, add_reqs=lambda reqs: None)
    scheduler.prefill_manager = SimpleNamespace(runnable=False)
    scheduler.step_id = 0
    scheduler._report_health = lambda **kwargs: None
    scheduler.receive_msg = lambda **kwargs: []
    scheduler.cache_manager = SimpleNamespace(check_integrity=lambda: None)
    scheduler.engine_stream_ctx = nullcontext()
    scheduler.stream = object()
    scheduler.feedback = []
    scheduler.policy_controller = SimpleNamespace(on_step_completed=lambda **kw: scheduler.feedback.append(kw))
    scheduler.replies = []
    scheduler.send_result = scheduler.replies.append
    scheduler._load_token_ids = lambda inp: None
    scheduler._write_token_ids = lambda inp, out: None
    scheduler.copies = []

    def engine_forward(batch, sample_args):
        runtime.log.append(("engine_forward",))
        clock.advance(3)
        for req in batch.reqs:
            req.complete_one()
        copy = CopyDone(runtime, clock)
        scheduler.copies.append(copy)
        return None, torch.tensor([42]), copy

    scheduler.engine = SimpleNamespace(
        stream=SimpleNamespace(wait_stream=lambda stream: None),
        max_seq_len=100, forward_batch=engine_forward,
    )

    def schedule_next():
        scheduler.step_id += 1
        clock.advance(2)
        req = Req(
            input_ids=torch.tensor([10, 11]), table_idx=0, cached_len=1,
            output_len=10, uid=scheduler.step_id,
            sampling_params=SamplingParams(ignore_eos=True), cache_handle=None,
        )
        return ForwardInput(
            batch=Batch(reqs=[req], phase="decode"), sample_args=None,
            load_indices=None, write_indices=None, decode_tokens=1,
        )

    scheduler._schedule_next_batch = schedule_next
    return scheduler


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
def test_scheduler_integration_preserves_results_policy_feedback_and_waits(
    harness, monkeypatch, overlap, enabled,
):
    profile, runtime, clock = harness
    monkeypatch.setattr("minisgl.scheduler.scheduler.time.monotonic_ns", clock)
    monkeypatch.setattr(torch.cuda, "synchronize", forbidden)
    monkeypatch.setattr(torch.cuda, "Event", forbidden)
    monkeypatch.setattr(torch.profiler, "profile", forbidden)
    monkeypatch.setattr(torch.profiler, "record_function", forbidden)
    if not enabled:
        monkeypatch.setattr(profile, "schedule", forbidden)
    scheduler = make_scheduler(profile if enabled else None, runtime, clock)
    if overlap:
        first = scheduler.overlap_loop(None)
        second = scheduler.overlap_loop(first)
        scheduler._process_last_data(second, None)
    else:
        scheduler.normal_loop()
        scheduler.normal_loop()
    assert [copy.waits for copy in scheduler.copies] == [1, 1]
    assert [reply.data[0].next_token for reply in scheduler.replies] == [42, 42]
    assert not any(reply.data[0].finished for reply in scheduler.replies)
    assert [entry["elapsed_ms"] for entry in scheduler.feedback] == ([12, 11] if overlap else [7, 7])
    assert all(entry["phase"] == "decode" for entry in scheduler.feedback)
    assert all(entry["decode_tokens"] == 1 for entry in scheduler.feedback)
    if enabled:
        assert len(profile.records) == 2
        assert len(runtime.events) == 4
        assert all(event.stream is scheduler.engine.stream for event in runtime.events)
        for index, item in enumerate(runtime.log):
            if item[0] == "query":
                assert ("copy_sync",) in runtime.log[:index]
        assert [item[0] for item in runtime.log if item[0] in ("record", "engine_forward")] == [
            "record", "engine_forward", "record", "record", "engine_forward", "record"
        ]
    else:
        assert not profile.records and not runtime.events and not runtime.traces
        assert not any(item[0].startswith("range") for item in runtime.log)


def test_scheduler_reset_hook_runs_after_metrics_replacement(harness):
    profile, runtime, clock = harness
    profile.trace_path = profile.path.with_name("trace.json")
    scheduler = make_scheduler(profile, runtime, clock)
    replacement = object()
    scheduler._new_scheduling_metrics = lambda: replacement
    original_start = runtime.profile

    def checked_start(**kwargs):
        assert scheduler.scheduling_metrics is replacement
        return original_start(**kwargs)

    runtime.profiler.profile = checked_start
    scheduler._process_one_msg(ResetSchedulerMetricsBackendMsg())
    assert runtime.traces[0].starts == 1
    profile.close()


@pytest.mark.parametrize("sync_fails", [False, True])
def test_shutdown_exports_after_existing_device_sync_even_when_it_fails(
    harness, monkeypatch, sync_fails,
):
    profile, runtime, clock = harness
    profile.trace_path = profile.path.with_name("trace.json")
    profile.on_metrics_reset()
    _, span = schedule(profile, clock)
    forward(profile, clock, span)
    observe(profile, clock, span)
    scheduler = make_scheduler(profile, runtime, clock)
    scheduler.device = object()
    order = []

    def synchronize(device):
        assert device is scheduler.device
        assert not profile.path.exists()
        order.append("device_sync")
        runtime.events[-1].ready = True
        if sync_fails:
            raise RuntimeError("existing sync failed")

    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    monkeypatch.setattr("minisgl.scheduler.scheduler.logger.info_rank0", lambda *args: None)
    scheduler.sync_all_ranks = lambda: order.append("ranks")
    scheduler.scheduling_metrics = SimpleNamespace(snapshot=lambda: {})
    scheduler.scheduler_metrics_path = None
    scheduler.health_reporter = SimpleNamespace(emit=lambda event: None)
    scheduler.engine.shutdown = lambda: order.append("engine_shutdown")
    if sync_fails:
        with pytest.raises(RuntimeError, match="existing sync failed"):
            scheduler.shutdown()
    else:
        scheduler.shutdown()
        assert order == ["device_sync", "ranks", "engine_shutdown"]
    assert order.count("device_sync") == 1
    assert profile.path.exists() and profile.trace_path.exists()
    assert span.record.gpu_forward_ms == 7.25


@pytest.mark.parametrize("overlap", [False, True])
def test_fatal_run_loop_exports_and_preserves_original_exception(harness, monkeypatch, overlap):
    profile, runtime, clock = harness
    profile.trace_path = profile.path.with_name("trace.json")
    profile.on_metrics_reset()
    scheduler = make_scheduler(profile, runtime, clock)
    monkeypatch.setattr("minisgl.scheduler.scheduler.ENV.DISABLE_OVERLAP_SCHEDULING", not overlap)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: scheduler.stream)
    monkeypatch.setattr(torch.cuda, "synchronize", forbidden)
    original = ValueError("engine failure")

    def fail(*args):
        raise original

    scheduler.normal_loop = scheduler.overlap_loop = fail
    with pytest.raises(ValueError) as caught:
        scheduler.run_forever()
    assert caught.value is original
    assert profile.path.exists() and profile.trace_path.exists()
    assert json.loads(profile.path.read_text())["close_reason"] == "exception"
    assert runtime.traces[0].stops == runtime.traces[0].exports == 1
