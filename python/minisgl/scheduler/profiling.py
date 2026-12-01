"""Opt-in, bounded scheduler diagnostics, independent of scheduling policy.

MINISGL_STEP_PROFILE_PATH enables rank-zero JSON output on shutdown. Optional
MINISGL_TORCH_TRACE_PATH captures CPU/CUDA activity after the first metrics reset,
until idle after work or 256 forwards/scheduling attempts. That reset also discards warmup records;
later resets do not restart the one-shot capture or change its clock reference.
Both files are replaced atomically from a temporary file in the same directory.

All step timestamps are milliseconds from epoch_monotonic_ns. epoch_unix_ns is
the corresponding wall-clock reference for Chrome trace correlation (also added
as trace metadata). gpu_forward_ms covers engine.forward_batch, including sampling
and the output copy, not just model kernels. Host timestamps describe enqueue and
observation, NOT GPU start/end times. Chunk fields aggregate unpadded prefill work.
No request objects, identifiers, tensor values, shapes, or stacks are retained.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

MAX_STEP_RECORDS = 10_000
MAX_TRACE_STEPS = 256
logger = logging.getLogger(__name__)


@dataclass
class ScheduleTiming:
    start_ns: int = 0
    end_ns: int = 0


@dataclass
class StepRecord:
    step_id: int
    phase: str
    batch_size: int
    prefill_tokens: int
    decode_tokens: int
    chunk_count: int
    chunk_tokens_sum: int
    chunk_tokens_min: int
    chunk_tokens_max: int
    schedule_start_ms: float
    schedule_end_ms: float
    cpu_schedule_ms: float
    dispatch_ms: float | None = None
    forward_start_ms: float | None = None
    forward_end_ms: float | None = None
    result_sync_start_ms: float | None = None
    observed_ms: float | None = None
    host_dispatch_to_observe_ms: float | None = None
    result_sync_wait_ms: float | None = None
    gpu_forward_ms: float | None = None
    gpu_timing_status: str = "not_recorded"
    status: str = "scheduled"


@dataclass
class StepSpan:
    record: StepRecord
    start_event: Any = None
    end_event: Any = None
    copy_observed: bool = False

    def release(self) -> None:
        self.start_event = self.end_event = None


def _atomic_write(path: Path, write: Callable[[str], None]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    # Aggregate diagnostics from a root container must remain readable on its host bind mount.
    os.fchmod(fd, 0o644)
    os.close(fd)
    try:
        write(temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class StepProfiler:
    """Single scheduler-thread owner. Never synchronizes a CUDA event or stream."""

    @classmethod
    def from_env(cls, *, rank: int = 0) -> StepProfiler | None:
        path = os.environ.get("MINISGL_STEP_PROFILE_PATH")
        if not path or rank != 0:
            return None
        return cls(path, trace_path=os.environ.get("MINISGL_TORCH_TRACE_PATH"))

    def __init__(
        self,
        path: str,
        *,
        trace_path: str | None = None,
        max_records: int = MAX_STEP_RECORDS,
        trace_step_limit: int = MAX_TRACE_STEPS,
        torch_module: Any = None,
        clock_ns: Callable[[], int] = time.monotonic_ns,
        wall_clock_ns: Callable[[], int] = time.time_ns,
    ) -> None:
        if torch_module is None:
            import torch as torch_module

        self._torch = torch_module
        self.path = Path(path)
        self.trace_path = Path(trace_path) if trace_path else None
        self.max_records = max(1, min(max_records, MAX_STEP_RECORDS))
        self.trace_step_limit = max(1, min(trace_step_limit, MAX_TRACE_STEPS))
        self._clock_ns = clock_ns
        self._wall_clock_ns = wall_clock_ns
        self.epoch_monotonic_ns = clock_ns()
        self.epoch_unix_ns = wall_clock_ns()
        self.records: list[StepRecord] = []
        self._pending: dict[int, StepSpan] = {}
        self.dropped_steps = 0
        self.errors: dict[str, int] = {}
        self._reset_seen = False
        self._closed = False
        self._trace: Any = None
        self._trace_active = False
        self.trace_steps = 0
        self.trace_schedule_steps = 0
        self.trace_status = "not_started" if trace_path else "disabled"
        self.trace_stop_reason: str | None = None
        if self.trace_path is not None and self.trace_path.absolute() == self.path.absolute():
            self.trace_path = None
            self.trace_status = "error"
            self._error("trace_path_collision")

    def _error(self, stage: str) -> None:
        self.errors[stage] = self.errors.get(stage, 0) + 1
        if self.errors[stage] == 1:
            # Exception strings can include user data; only log a fixed stage name.
            logger.warning("Step profiling failed at %s; serving continues", stage)

    def _relative_ms(self, timestamp_ns: int) -> float:
        return (timestamp_ns - self.epoch_monotonic_ns) / 1_000_000

    @contextmanager
    def _range(self, name: str) -> Iterator[None]:
        scope = None
        try:
            scope = self._torch.profiler.record_function(name)
            scope.__enter__()
        except Exception:
            scope = None
            self._error("range_enter")
        try:
            yield
        finally:
            if scope is not None:
                try:
                    scope.__exit__(None, None, None)
                except Exception:
                    self._error("range_exit")

    @contextmanager
    def schedule(self) -> Iterator[ScheduleTiming | None]:
        if self._trace_active:
            if self.trace_schedule_steps >= self.trace_step_limit:
                self._stop_trace("schedule_limit")
            else:
                self.trace_schedule_steps += 1
        if self._closed or len(self.records) >= self.max_records:
            yield None
            return
        with self._range("minisgl.schedule"):
            timing = ScheduleTiming(start_ns=self._clock_ns())
            try:
                yield timing
            finally:
                timing.end_ns = self._clock_ns()

    def record_step(
        self, step_id: int, forward_input: Any, timing: ScheduleTiming | None
    ) -> StepSpan | None:
        if self._closed:
            return None
        if timing is None or len(self.records) >= self.max_records:
            self.dropped_steps += 1
            return None
        batch = forward_input.batch
        count = total = minimum = maximum = 0
        if batch.is_prefill:
            for req in batch.reqs:
                length = req.extend_len
                minimum = min(minimum, length) if count else length
                maximum = max(maximum, length)
                count += 1
                total += length
        record = StepRecord(
            step_id=step_id,
            phase=batch.phase,
            batch_size=len(batch.reqs),
            prefill_tokens=forward_input.prefill_tokens,
            decode_tokens=forward_input.decode_tokens,
            chunk_count=count,
            chunk_tokens_sum=total,
            chunk_tokens_min=minimum,
            chunk_tokens_max=maximum,
            schedule_start_ms=self._relative_ms(timing.start_ns),
            schedule_end_ms=self._relative_ms(timing.end_ns),
            cpu_schedule_ms=(timing.end_ns - timing.start_ns) / 1_000_000,
        )
        self.records.append(record)
        span = StepSpan(record)
        self._pending[step_id] = span
        return span

    def _owns(self, span: StepSpan | None) -> bool:
        return span is not None and self._pending.get(span.record.step_id) is span

    @contextmanager
    def forward(self, span: StepSpan | None, stream: Any, dispatch_ns: int) -> Iterator[None]:
        if self._trace_active and self.trace_steps >= self.trace_step_limit:
            self._stop_trace("step_limit")
        if self._trace_active:
            self.trace_steps += 1
        if not self._owns(span):
            yield
            return
        record = span.record
        record.dispatch_ms = self._relative_ms(dispatch_ns)
        record.status = "dispatched"
        with self._range("minisgl.forward"):
            try:
                span.start_event = self._torch.cuda.Event(enable_timing=True)
                span.end_event = self._torch.cuda.Event(enable_timing=True)
                record.forward_start_ms = self._relative_ms(self._clock_ns())
                span.start_event.record(stream)
                record.gpu_timing_status = "pending"
            except Exception:
                record.gpu_timing_status = "error"
                span.release()
                self._error("event_start")
            try:
                yield
            except BaseException:
                record.status = "forward_error"
                record.gpu_timing_status = "unobserved"
                span.release()
                self._pending.pop(record.step_id, None)
                raise
            finally:
                if span.end_event is not None:
                    try:
                        # copy_done was recorded inside forward_batch, BEFORE this event.
                        span.end_event.record(stream)
                    except Exception:
                        record.gpu_timing_status = "error"
                        span.release()
                        self._error("event_end")
                record.forward_end_ms = self._relative_ms(self._clock_ns())

    @contextmanager
    def result_sync(self, span: StepSpan | None) -> Iterator[None]:
        if not self._owns(span):
            yield
            return
        record = span.record
        with self._range("minisgl.result_sync"):
            start_ns = self._clock_ns()
            record.result_sync_start_ms = self._relative_ms(start_ns)
            try:
                yield  # The caller performs its EXISTING copy_done.synchronize().
            except BaseException:
                record.status = "sync_error"
                raise
            else:
                observed_ns = self._clock_ns()
                span.copy_observed = True
                record.status = "observed"
                record.observed_ms = self._relative_ms(observed_ns)
                record.result_sync_wait_ms = (observed_ns - start_ns) / 1_000_000
                if record.dispatch_ms is not None:
                    record.host_dispatch_to_observe_ms = record.observed_ms - record.dispatch_ms

    def observe(self) -> None:
        """Called after policy feedback so diagnostic work cannot feed its estimator."""
        self._collect_ready()
        if self._trace_active and self.trace_steps >= self.trace_step_limit:
            self._stop_trace("step_limit")

    def _collect_ready(self) -> None:
        for step_id, span in tuple(self._pending.items()):
            if not span.copy_observed:
                continue
            if span.end_event is not None:
                try:
                    # Never assume the later end event is ready after the copy wait.
                    if not span.end_event.query():
                        continue
                    span.record.gpu_forward_ms = span.start_event.elapsed_time(span.end_event)
                    span.record.gpu_timing_status = "ready"
                except Exception:
                    span.record.gpu_timing_status = "error"
                    self._error("event_elapsed")
            span.release()
            self._pending.pop(step_id, None)

    def on_metrics_reset(self) -> None:
        if self._closed or self._reset_seen:
            return
        self._reset_seen = True
        for span in self._pending.values():
            span.release()
        self._pending.clear()
        self.records.clear()
        self.dropped_steps = 0
        self.epoch_monotonic_ns = self._clock_ns()
        self.epoch_unix_ns = self._wall_clock_ns()
        if self.trace_path is None:
            return
        try:
            profiler = self._torch.profiler
            self._trace = profiler.profile(
                activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.CUDA],
                record_shapes=False,
                profile_memory=False,
                with_stack=False,
                with_flops=False,
                with_modules=False,
            )
            self._trace.start()
            self._trace_active = True
            self.trace_status = "recording"
        except Exception:
            self._error("trace_start")
            if self._trace is not None:
                try:
                    self._trace.stop()
                except Exception:
                    self._error("trace_stop")
            self._trace = None
            self.trace_status = "error"
            return
        try:
            self._trace.add_metadata_json("minisgl_step_profile", json.dumps(self._epoch()))
        except Exception:
            self._error("trace_metadata")

    def _stop_trace(self, reason: str) -> None:
        if not self._trace_active:
            return
        self._trace_active = False
        self.trace_stop_reason = reason
        try:
            # Kineto finalization may synchronize once, never once per scheduler step.
            self._trace.stop()
            self.trace_status = "stopped"
        except Exception:
            self.trace_status = "error"
            self._error("trace_stop")

    def idle(self) -> None:
        self._collect_ready()
        # A reset arrives before the workload; do not consume the capture on empty polls.
        if self._trace_active and self.trace_steps:
            self._stop_trace("idle")

    def _epoch(self) -> dict:
        return {
            "epoch_monotonic_ns": self.epoch_monotonic_ns,
            "epoch_unix_ns": self.epoch_unix_ns,
            "timestamp_unit": "ms_relative_to_epoch_monotonic_ns",
        }

    def close(self, *, reason: str = "shutdown") -> None:
        if self._closed:
            return
        self._closed = True
        self._stop_trace(reason)
        self._collect_ready()
        for span in self._pending.values():
            if span.record.gpu_timing_status == "pending":
                span.record.gpu_timing_status = "not_ready" if span.copy_observed else "unobserved"
            span.release()
        self._pending.clear()
        if self._trace is not None:
            try:
                if self.trace_status == "stopped":
                    _atomic_write(self.trace_path, self._trace.export_chrome_trace)
                    self.trace_status = "exported"
            except Exception:
                self.trace_status = "error"
                self._error("trace_export")
            finally:
                self._trace = None
        payload = {
            "schema_version": 1,
            "rank": 0,
            **self._epoch(),
            "metrics_reset_seen": self._reset_seen,
            "max_records": self.max_records,
            "dropped_steps": self.dropped_steps,
            "close_reason": reason,
            "trace": {
                "status": self.trace_status,
                "step_limit": self.trace_step_limit,
                "steps": self.trace_steps,
                "schedule_steps": self.trace_schedule_steps,
                "stop_reason": self.trace_stop_reason,
            },
            "errors": dict(self.errors),
            "records": [asdict(record) for record in self.records],
        }
        try:
            def write(path: str) -> None:
                with open(path, "w", encoding="utf-8") as output:
                    json.dump(payload, output, allow_nan=False)
                    output.write("\n")

            _atomic_write(self.path, write)
        except Exception:
            self._error("step_export")
