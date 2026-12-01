from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from typing import NamedTuple

import pytest
import torch

from minisgl.core import Batch, Req, SamplingParams
from minisgl.kvcache import BaseCacheHandle
from minisgl.scheduler.decode import DecodeManager
from minisgl.scheduler.lifecycle import LifecycleRegistry, RequestLifecycleState
from minisgl.scheduler.profiling import StepProfiler
from minisgl.scheduler.scheduler import ForwardInput, Scheduler


class FakeEvent:
    def __init__(self, **kwargs) -> None:
        self.sync_count = 0

    def record(self, stream=None) -> None:
        pass

    def synchronize(self) -> None:
        self.sync_count += 1

    def query(self) -> bool:
        return True

    def elapsed_time(self, other) -> float:
        return 0.1


class FakeOutput(NamedTuple):
    next_tokens_gpu: torch.Tensor
    next_tokens_cpu: torch.Tensor
    copy_done_event: FakeEvent


class FakeEngine:
    def __init__(self, max_seq_len: int) -> None:
        self.max_seq_len = max_seq_len
        self.stream = SimpleNamespace(wait_stream=lambda stream: None)
        self.outputs: list[FakeOutput] = []

    def forward_batch(self, batch, args) -> FakeOutput:
        for req in batch.reqs:
            assert req.can_decode(), "dispatched beyond the requested output limit"
            assert req.device_len < self.max_seq_len - 1, "dispatched beyond context limit"
            req.complete_one()
        tokens = torch.tensor([100 + len(self.outputs)], dtype=torch.int32)
        output = FakeOutput(tokens, tokens, FakeEvent())
        self.outputs.append(output)
        return output


def make_scheduler(monkeypatch, tmp_path, *, output_len, max_seq_len, profiling):
    def reject_cuda(*args, **kwargs):
        raise AssertionError("CPU regression test must not initialize CUDA")

    monkeypatch.setattr(torch.cuda, "_lazy_init", reject_cuda)
    monkeypatch.setattr(
        "minisgl.scheduler.scheduler.logger",
        SimpleNamespace(
            debug_rank0=lambda *args, **kwargs: None,
            warning_rank0=lambda *args, **kwargs: None,
        ),
    )
    req = Req(
        input_ids=torch.tensor([10, 11], dtype=torch.int32),
        table_idx=0,
        cached_len=0,
        output_len=output_len,
        uid=1,
        sampling_params=SamplingParams(max_tokens=output_len, ignore_eos=True),
        cache_handle=BaseCacheHandle(cached_len=0),
    )
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.engine = FakeEngine(max_seq_len)
    scheduler.engine_stream_ctx = nullcontext()
    scheduler.stream = object()
    scheduler.decode_manager = DecodeManager()
    scheduler.prefill_manager = SimpleNamespace(runnable=True)
    scheduler.lifecycle_registry = LifecycleRegistry()
    lifecycle = scheduler.lifecycle_registry.create(
        req.uid, input_tokens=2, requested_output_tokens=output_len
    )
    lifecycle.transition(RequestLifecycleState.WAITING)
    scheduler._selected_reqs = {}
    scheduler._inflight_reqs = {}
    scheduler._cancelled_uids = set()
    scheduler.finished_reqs = set()
    scheduler.eos_token_id = -1
    scheduler.step_id = 0
    scheduler.replies = []
    scheduler.released = []
    scheduler.completed = []
    scheduler.feedback = []
    scheduler.policy_controller = SimpleNamespace(
        on_step_completed=lambda **values: scheduler.feedback.append(values),
        on_request_finished=scheduler.completed.append,
    )
    scheduler.send_result = lambda reply: scheduler.replies.extend(reply.data)
    scheduler._free_req_resources = lambda request: scheduler.released.append(request.uid)
    scheduler._record_terminal_lifecycle = lambda lifecycle: None
    scheduler._report_health = lambda **kwargs: None
    scheduler.receive_msg = lambda **kwargs: []
    scheduler._load_token_ids = lambda forward_input: None
    scheduler._write_token_ids = lambda forward_input, output: None
    scheduler._step_profiler = (
        StepProfiler(
            str(tmp_path / "unused-profile.json"),
            torch_module=SimpleNamespace(
                cuda=SimpleNamespace(Event=FakeEvent),
                profiler=SimpleNamespace(record_function=lambda name: nullcontext()),
            ),
        )
        if profiling
        else None
    )

    def schedule_next_batch():
        scheduler.step_id += 1
        if scheduler.prefill_manager.runnable:
            scheduler.prefill_manager.runnable = False
            lifecycle.transition(RequestLifecycleState.PREFILL_SELECTED)
            batch = Batch(reqs=[req], phase="prefill")
        else:
            batch = scheduler.decode_manager.schedule_next_batch()
        if batch is None:
            return None
        return ForwardInput(
            batch=batch,
            sample_args=None,
            load_indices=torch.empty(0, dtype=torch.int64),
            write_indices=torch.empty(0, dtype=torch.int64),
            prefill_tokens=req.extend_len if batch.is_prefill else 0,
            decode_tokens=len(batch.reqs) if batch.is_decode else 0,
        )

    scheduler._schedule_next_batch = schedule_next_batch
    return scheduler, req, lifecycle


@pytest.mark.parametrize("profiling", [False, True])
@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize(
    ("output_len", "max_seq_len", "expected_tokens"),
    [(1, 64, 1), (2, 64, 2), (4, 64, 4), (16, 64, 16), (6, 8, 5)],
    ids=["one-token", "two-tokens", "four-tokens", "sixteen-tokens", "context-boundary"],
)
def test_completion_delivers_final_token_once(
    monkeypatch, tmp_path, profiling, overlap, output_len, max_seq_len, expected_tokens
) -> None:
    scheduler, req, lifecycle = make_scheduler(
        monkeypatch,
        tmp_path,
        output_len=output_len,
        max_seq_len=max_seq_len,
        profiling=profiling,
    )
    last_data = None
    for _ in range(output_len + 3):
        if overlap:
            last_data = scheduler.overlap_loop(last_data)
        else:
            scheduler.normal_loop()
        if not (last_data or scheduler.prefill_manager.runnable or scheduler.decode_manager.runnable):
            break
    else:
        pytest.fail("request failed to drain")

    expected = list(range(100, 100 + expected_tokens))
    assert [reply.next_token for reply in scheduler.replies] == expected
    assert [reply.finished for reply in scheduler.replies] == [False] * (expected_tokens - 1) + [True]
    assert req.host_ids.tolist() == [10, 11] + expected
    assert lifecycle.generated_tokens == expected_tokens
    assert lifecycle.state == RequestLifecycleState.COMPLETED
    assert scheduler.completed == [req.uid]
    assert scheduler.released == [req.uid]
    assert not scheduler._inflight_reqs
    assert not scheduler.finished_reqs
    assert len(scheduler.engine.outputs) == expected_tokens
    assert len(scheduler.feedback) == expected_tokens
    assert all(output.copy_done_event.sync_count == 1 for output in scheduler.engine.outputs)
    if profiling:
        assert len(scheduler._step_profiler.records) == expected_tokens
        assert all(record.status == "observed" for record in scheduler._step_profiler.records)
        assert not scheduler._step_profiler.errors
