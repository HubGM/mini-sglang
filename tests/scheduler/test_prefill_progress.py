from __future__ import annotations

import pytest
import torch

from minisgl.core import SamplingParams
from minisgl.kvcache import BaseCacheHandle
from minisgl.scheduler.decode import DecodeManager
from minisgl.scheduler.prefill import ChunkedReq, PrefillManager
from minisgl.scheduler.table import TableManager
from minisgl.scheduler.utils import PendingReq


class FakeCache:
    def __init__(self, available_size=128) -> None:
        self.available_size = available_size
        self.matched = []
        self.locked = []

    def match_req(self, pending):
        self.matched.append(pending.uid)
        return BaseCacheHandle(cached_len=0), torch.empty(0, dtype=torch.int32)

    def lock(self, handle):
        self.locked.append(handle)

    def unlock(self, handle):
        self.locked.remove(handle)


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    def reject_cuda(*args, **kwargs):
        raise AssertionError("CPU regression test must not initialize CUDA")

    monkeypatch.setattr(torch.cuda, "_lazy_init", reject_cuda)
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)


def pending(uid, input_len=2):
    return PendingReq(
        uid,
        torch.arange(input_len, dtype=torch.int32),
        SamplingParams(max_tokens=2),
    )


def make_manager(*, slots=1, available_kv=128):
    tables = TableManager(slots, torch.zeros((slots, 32), dtype=torch.int32))
    return PrefillManager(FakeCache(available_kv), tables, DecodeManager())


def add_continuation(manager, uid=1):
    request = pending(uid, input_len=8)
    chunk = ChunkedReq(
        input_ids=request.input_ids[:2],
        table_idx=manager.table_manager.allocate(),
        cached_len=0,
        output_len=request.output_len,
        uid=uid,
        sampling_params=request.sampling_params,
        cache_handle=BaseCacheHandle(cached_len=0),
    )
    chunk.complete_one()
    request.chunked_req = chunk
    return request


@pytest.mark.parametrize("resource", ["table", "kv"])
@pytest.mark.parametrize("explicit_priority", [False, True])
def test_blocked_new_admission_does_not_starve_existing_continuation(resource, explicit_priority):
    manager = make_manager(slots=1 if resource == "table" else 3, available_kv=8)
    continuation = add_continuation(manager)
    blocked = pending(2, input_len=16)
    lower_priority_new = pending(3)
    manager.pending_list = [blocked, lower_priority_new, continuation]
    priorities = [2, 3, 1] if explicit_priority else None
    original_slot = continuation.chunked_req.table_idx
    original_handle = continuation.chunked_req.cache_handle

    for remaining in (4, 2, 0):
        batch = manager.schedule_next_batch(8, priority_uids=priorities, max_chunk_tokens=2)

        assert batch is not None
        assert [req.uid for req in batch.reqs] == [continuation.uid]
        req = batch.reqs[0]
        assert req.extend_len == 2
        assert req.table_idx == original_slot
        assert req.cache_handle is original_handle
        req.complete_one()
        assert 8 - req.cached_len == remaining
        if not explicit_priority and remaining:
            # Keep the blocked admission ahead of the continuation on every step.
            manager.pending_list = [blocked, lower_priority_new, continuation]

    assert manager.pending_list == [blocked, lower_priority_new]
    assert lower_priority_new.uid not in manager.cache_manager.matched
    assert not manager.cache_manager.locked
    assert manager.table_manager.available_size == (0 if resource == "table" else 2)


@pytest.mark.parametrize("priority", [(2, 1), (1, 2)])
def test_admittable_requests_keep_policy_order(priority):
    manager = make_manager(slots=2)
    continuation = add_continuation(manager)
    new = pending(2)
    manager.pending_list = [new, continuation]

    batch = manager.schedule_next_batch(4, priority_uids=priority, max_chunk_tokens=2)

    assert batch is not None
    assert [req.uid for req in batch.reqs] == list(priority)
    assert sum(req.extend_len for req in batch.reqs) == 4
    assert manager.pending_list == [continuation]
    assert manager.table_manager.available_size == 0


def test_blocked_new_admission_does_not_let_later_new_request_overtake():
    manager = make_manager(slots=2, available_kv=8)
    blocked = pending(1, input_len=16)
    smaller = pending(2)
    manager.pending_list = [blocked, smaller]

    assert manager.schedule_next_batch(8) is None
    assert manager.pending_list == [blocked, smaller]
    assert manager.cache_manager.matched == [blocked.uid]
    assert manager.table_manager.available_size == 2


def test_exhausted_budget_does_not_advance_continuation():
    manager = make_manager(slots=2)
    continuation = add_continuation(manager)
    original_chunk = continuation.chunked_req
    new = pending(2)
    manager.pending_list = [new, continuation]

    batch = manager.schedule_next_batch(2, priority_uids=[2, 1], max_chunk_tokens=2)

    assert batch is not None
    assert [req.uid for req in batch.reqs] == [new.uid]
    assert manager.pending_list == [continuation]
    assert continuation.chunked_req is original_chunk
    assert original_chunk.cached_len == 2
    assert manager.schedule_next_batch(0) is None
