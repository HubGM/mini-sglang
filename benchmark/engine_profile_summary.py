"""Pure, aggregate-only summaries of Prompt6C step JSON and Chrome traces.

Step durations are milliseconds; Chrome X-event timestamps/durations are
microseconds, irrespective of displayTimeUnit. Kernel busy time is the interval
union across streams on ONE GPU. It excludes copies and CPU work and is scoped
only to the first-kernel-start through last-kernel-end capture window, not the
whole benchmark measurement. No I/O, CUDA, or profiler dependencies are needed.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Iterable

_STEP_TIMINGS = (
    "gpu_forward_ms",
    "cpu_schedule_ms",
    "result_sync_wait_ms",
    "host_dispatch_to_observe_ms",
)
_CAPTURE_WARNING = (
    "Kernel busy_fraction covers only the first-to-last-kernel window of the bounded "
    "trace capture, not whole-measurement GPU utilization. It is not SM occupancy; "
    "copies and CPU activity are excluded. Step event durations may cover more steps."
)


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _count(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _distribution(values: Iterable[Any]) -> dict[str, Any]:
    ordered = sorted(float(value) for value in values if _finite(value) and value >= 0)

    def percentile(q: float) -> float | None:
        if not ordered:
            return None
        position = (len(ordered) - 1) * q
        low, high = math.floor(position), math.ceil(position)
        fraction = position - low
        return ordered[low] * (1 - fraction) + ordered[high] * fraction

    return {
        "count": len(ordered),
        "sum": math.fsum(ordered),
        "p50": percentile(0.50),
        "p95": percentile(0.95),
        "p99": percentile(0.99),
    }


def summarize_profile(step_json_dict: dict, trace_json_dict: dict) -> dict[str, Any]:
    """Return JSON-safe aggregates without mutating either input.

    Only finite nonnegative step durations are sampled. Only positive-duration,
    finite Chrome events with ph='X' and category 'kernel' form kernel intervals.
    Gaps are strictly positive idle intervals BETWEEN merged busy intervals, not
    differences between adjacent launch times. Quantiles use linear interpolation.
    Explicitly mixed GPU device IDs are rejected instead of conflating devices.
    The only event names retained are the ten kernel names with largest summed
    duration; their sums can overlap and are not the kernel union busy time.
    """
    raw_records = step_json_dict.get("records", [])
    if not isinstance(raw_records, list):
        raw_records = []
    records = [record for record in raw_records if isinstance(record, dict)]
    phases = Counter(
        record.get("phase") if record.get("phase") in ("prefill", "decode") else "unknown"
        for record in records
    )
    steps = {
        "count": len(records),
        "count_by_phase": {phase: phases[phase] for phase in ("prefill", "decode", "unknown")},
        "invalid_record_count": len(raw_records) - len(records),
        **{field: _distribution(record.get(field) for record in records) for field in _STEP_TIMINGS},
    }

    events = trace_json_dict.get("traceEvents", [])
    if not isinstance(events, list):
        events = []
    intervals: list[tuple[float, float]] = []
    durations: list[float] = []
    names: dict[str, list[float]] = {}
    device_ids: set[int] = set()
    missing_device_count = invalid_kernel_count = 0
    for event in events:
        if not isinstance(event, dict) or event.get("ph") != "X":
            continue
        category = event.get("cat")
        if not isinstance(category, str) or "kernel" not in category.split(","):
            continue
        start, duration = event.get("ts"), event.get("dur")
        if not _finite(start) or not _finite(duration) or duration <= 0:
            invalid_kernel_count += 1
            continue
        end = start + duration
        if not math.isfinite(end):
            invalid_kernel_count += 1
            continue
        args = event.get("args")
        device = _count(args.get("device")) if isinstance(args, dict) else None
        if device is None:
            missing_device_count += 1
        else:
            device_ids.add(device)
        intervals.append((start, end))
        durations.append(duration)
        name = event.get("name")
        if isinstance(name, str):
            names.setdefault(name, []).append(duration)
    if len(device_ids) > 1:
        raise ValueError("Kernel trace contains multiple GPUs; summarize one GPU at a time")

    merged: list[list[float]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    busy_us = math.fsum(end - start for start, end in merged)
    window_us = merged[-1][1] - merged[0][0] if merged else 0.0
    gaps = [current[0] - previous[1] for previous, current in zip(merged, merged[1:])]
    top_names = [
        {"name": name, "count": len(samples), "sum_duration_us": math.fsum(samples)}
        for name, samples in names.items()
    ]
    top_names.sort(key=lambda item: (-item["sum_duration_us"], -item["count"], item["name"]))
    trace = {
        "kernel_count": len(intervals),
        "invalid_kernel_event_count": invalid_kernel_count,
        "kernel_duration_sum_us": math.fsum(durations),
        "kernel_union_time_us": busy_us,
        "kernel_window_us": window_us,
        "busy_fraction": busy_us / window_us if window_us > 0 else None,
        "inter_kernel_gaps_us": _distribution(gaps),
        "top_kernel_names": top_names[:10],
        "kernel_events_missing_device": missing_device_count,
    }

    metadata = step_json_dict.get("trace", {})
    if not isinstance(metadata, dict):
        metadata = {}
    limit = _count(metadata.get("step_limit"))
    status = metadata.get("status")
    stop_reason = metadata.get("stop_reason")
    coverage = {
        "bounded_capture": True,
        "whole_measurement_utilization": False,
        "trace_step_limit": limit if limit is not None else 256,
        "trace_step_limit_source": "profile_metadata" if limit is not None else "default_256",
        "trace_steps": _count(metadata.get("steps")),
        "trace_schedule_steps": _count(metadata.get("schedule_steps")),
        "trace_status": status if status in (
            "not_started", "disabled", "recording", "stopped", "exported", "error"
        ) else "unknown",
        "trace_stop_reason": stop_reason if stop_reason in (
            "idle", "step_limit", "schedule_limit", "shutdown", "exception"
        ) else None,
        "step_record_limit": _count(step_json_dict.get("max_records")),
        "step_records_dropped": _count(step_json_dict.get("dropped_steps")),
        "metrics_reset_seen": (
            step_json_dict.get("metrics_reset_seen")
            if isinstance(step_json_dict.get("metrics_reset_seen"), bool) else None
        ),
    }
    warnings = [_CAPTURE_WARNING]
    if missing_device_count:
        warnings.append("Some kernel events lack a device ID; a single-GPU trace is assumed.")
    if invalid_kernel_count:
        warnings.append("Malformed or zero-duration kernel events were excluded.")
    if not intervals:
        warnings.append("No usable kernel intervals; kernel-window busy_fraction is unavailable.")
    return {
        "schema_version": 1,
        "steps": steps,
        "trace": trace,
        "coverage": coverage,
        "warnings": warnings,
    }
