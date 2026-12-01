import copy
import json

import pytest

from benchmark.engine_profile_summary import summarize_profile


def kernel(start, duration, *, name="kernel_a", stream=7, device=0, **extra):
    return {
        "ph": "X", "cat": "kernel", "ts": start, "dur": duration,
        "name": name, "args": {"stream": stream, "device": device}, **extra,
    }


def test_step_counts_and_interpolated_distributions_follow_actual_schema():
    steps = {
        "schema_version": 1,
        "max_records": 10000,
        "dropped_steps": 4,
        "metrics_reset_seen": True,
        "trace": {"status": "exported", "step_limit": 256, "steps": 2,
                  "schedule_steps": 3, "stop_reason": "idle"},
        "records": [
            {"phase": "prefill", "gpu_forward_ms": 10, "cpu_schedule_ms": 2,
             "result_sync_wait_ms": 0, "host_dispatch_to_observe_ms": 12},
            {"phase": "decode", "gpu_forward_ms": 30, "cpu_schedule_ms": 4,
             "result_sync_wait_ms": 6, "host_dispatch_to_observe_ms": 40},
            {"phase": "decode", "gpu_forward_ms": None, "cpu_schedule_ms": 6,
             "gpu_timing_status": "not_ready"},
        ],
    }
    result = summarize_profile(steps, {})
    assert result["steps"]["count"] == 3
    assert result["steps"]["count_by_phase"] == {"prefill": 1, "decode": 2, "unknown": 0}
    assert result["steps"]["gpu_forward_ms"] == pytest.approx(
        {"count": 2, "sum": 40, "p50": 20, "p95": 29, "p99": 29.8}
    )
    assert result["steps"]["cpu_schedule_ms"]["p50"] == 4
    assert result["steps"]["result_sync_wait_ms"]["p50"] == 3
    assert result["steps"]["host_dispatch_to_observe_ms"]["p50"] == 26
    assert result["coverage"]["trace_steps"] == 2
    assert result["coverage"]["trace_schedule_steps"] == 3
    assert result["coverage"]["trace_step_limit"] == 256
    assert result["coverage"]["trace_step_limit_source"] == "profile_metadata"
    assert result["coverage"]["step_records_dropped"] == 4
    assert result["coverage"]["metrics_reset_seen"] is True
    assert result["coverage"]["whole_measurement_utilization"] is False
    assert "not whole-measurement GPU utilization" in result["warnings"][0]


def test_kernel_union_merges_stream_overlap_containment_and_touching_intervals():
    events = [
        kernel(30, 10), kernel(5, 10, stream=8), kernel(2, 1, stream=9),
        kernel(15, 5), kernel(0, 10),
        {"ph": "X", "cat": "gpu_memcpy", "ts": -1000, "dur": 3000},
        {"ph": "X", "cat": "cpu_op", "ts": -2000, "dur": 6000},
    ]
    trace = summarize_profile({}, {"traceEvents": events})["trace"]
    assert trace["kernel_count"] == 5
    assert trace["kernel_duration_sum_us"] == 36
    assert trace["kernel_union_time_us"] == 30
    assert trace["kernel_window_us"] == 40
    assert trace["busy_fraction"] == 0.75
    assert trace["inter_kernel_gaps_us"] == {
        "count": 1, "sum": 10, "p50": 10, "p95": 10, "p99": 10,
    }


def test_gaps_are_between_union_intervals_with_microsecond_units():
    events = [kernel(100, 10), kernel(120, 5), kernel(155, 5), kernel(200, 5)]
    trace = summarize_profile({}, {"displayTimeUnit": "ms", "traceEvents": events})["trace"]
    assert trace["kernel_union_time_us"] == 25
    assert trace["kernel_window_us"] == 105
    assert trace["busy_fraction"] == pytest.approx(25 / 105)
    assert trace["inter_kernel_gaps_us"] == pytest.approx({
        "count": 3, "sum": 80, "p50": 30, "p95": 39, "p99": 39.8,
    })
    assert trace["kernel_window_us"] == (
        trace["kernel_union_time_us"] + trace["inter_kernel_gaps_us"]["sum"]
    )


def test_empty_and_single_kernel_windows_have_no_invented_gaps():
    empty = summarize_profile({}, {})
    assert empty["steps"]["count"] == 0
    assert empty["steps"]["gpu_forward_ms"] == {
        "count": 0, "sum": 0, "p50": None, "p95": None, "p99": None,
    }
    assert empty["trace"]["busy_fraction"] is None
    assert empty["trace"]["kernel_window_us"] == 0
    assert empty["coverage"]["trace_step_limit"] == 256
    assert empty["coverage"]["trace_steps"] is None
    single = summarize_profile({}, {"traceEvents": [kernel(100000, 8)]})["trace"]
    assert single["busy_fraction"] == 1
    assert single["kernel_window_us"] == 8
    assert single["inter_kernel_gaps_us"]["count"] == 0


def test_invalid_samples_and_non_kernel_events_are_not_counted():
    steps = {"records": [None, *(
        {"phase": "private-phase", "gpu_forward_ms": value}
        for value in (float("nan"), float("inf"), -1, True, "3", None, 0, 2)
    )]}
    events = [
        None, kernel(0, 1, ph="B"), kernel(0, 1, cat="not_kernel"),
        kernel(0, 0), kernel(0, -1), kernel(0, float("nan")),
        kernel(float("inf"), 1), kernel(True, 1), kernel(1, "2"),
        kernel(0, 2, cat="kernel,gpu"),
    ]
    result = summarize_profile(steps, {"traceEvents": events})
    assert result["steps"]["invalid_record_count"] == 1
    assert result["steps"]["count_by_phase"]["unknown"] == 8
    assert result["steps"]["gpu_forward_ms"]["count"] == 2
    assert result["trace"]["kernel_count"] == 1
    assert result["trace"]["invalid_kernel_event_count"] == 6
    assert "private-phase" not in json.dumps(result, allow_nan=False)
    assert summarize_profile({"records": None}, {"traceEvents": None})["steps"]["count"] == 0


def test_multiple_gpus_are_rejected_and_missing_device_is_explicit():
    with pytest.raises(ValueError, match="multiple GPUs"):
        summarize_profile({}, {"traceEvents": [kernel(0, 10), kernel(0, 10, device=1)]})
    result = summarize_profile({}, {"traceEvents": [kernel(0, 10, args={"stream": 7})]})
    assert result["trace"]["kernel_events_missing_device"] == 1
    assert any("single-GPU trace is assumed" in warning for warning in result["warnings"])


def test_only_top_ten_kernel_names_are_retained_without_mutating_inputs():
    steps = {"records": [{"phase": "prefill", "uid": "private-uid", "prompt": "private-prompt",
                          "token_ids": [123456789], "gpu_forward_ms": 3}]}
    events = [kernel(i * 100, i + 1, name=f"kernel_{i:02}") for i in range(12)]
    events.append(kernel(2000, 20, name="kernel_00"))
    events.append({"ph": "X", "cat": "user_annotation", "ts": 0, "dur": 100,
                   "name": "private-prompt", "args": {"request_id": "private-uid"}})
    trace = {"traceEvents": events, "request_ids": ["private-uid"]}
    before_steps, before_trace = copy.deepcopy(steps), copy.deepcopy(trace)
    result = summarize_profile(steps, trace)
    assert steps == before_steps and trace == before_trace
    top = result["trace"]["top_kernel_names"]
    assert len(top) == 10
    assert top[0] == {"name": "kernel_00", "count": 2, "sum_duration_us": 21}
    assert [item["name"] for item in top[1:]] == [f"kernel_{i:02}" for i in range(11, 2, -1)]
    encoded = json.dumps(result, allow_nan=False)
    assert all(secret not in encoded for secret in ("private-uid", "private-prompt", "123456789"))


def test_bounded_trace_coverage_is_separate_from_all_recorded_step_timings():
    steps = {
        "records": [{"phase": "decode", "gpu_forward_ms": 2}] * 1000,
        "trace": {"steps": 256, "schedule_steps": 256, "step_limit": 256,
                  "stop_reason": "step_limit", "status": "exported"},
        "max_records": 10000, "dropped_steps": 0,
    }
    result = summarize_profile(steps, {"traceEvents": [kernel(10, 1), kernel(20, 1)]})
    assert result["steps"]["gpu_forward_ms"]["sum"] == 2000
    assert result["trace"]["kernel_union_time_us"] == 2
    assert result["coverage"]["bounded_capture"] is True
    assert result["coverage"]["trace_steps"] == 256
    assert result["coverage"]["trace_stop_reason"] == "step_limit"
    assert result["coverage"]["whole_measurement_utilization"] is False
