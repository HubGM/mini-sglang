"""One Prompt6C HTTP run; server lifecycle and scheduler validity belong to the controller.

Public helpers: build_expanded_workload, trace_fingerprint, collect_results,
build_summary, parse_args, and async run. Nothing here starts a model server.
"""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import json
import math
import os
import tempfile
import time
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Iterable, Sequence

import httpx

from benchmark.deadline_experiment import (
    WORKLOADS,
    AutoTokenizer,
    GpuSampler,
    RequestMetric,
    WorkItem,
    build_workload,
    get_health,
    run_one,
    summarize,
    wait_for_idle,
    warm_up,
)

SCHEMA_VERSION = 1
REQUESTS_PER_CYCLE = {"mixed": 30, "long-prefill-interference": 30, "starvation-stress": 40}
WORKLOAD_PERIOD_S = {
    "mixed": 30 / 8,
    "long-prefill-interference": 30 / 10,
    "starvation-stress": 36 * 0.08,  # 40 / (40 / 2.88), not the last arrival (2.80).
}


def _encoded(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _trace_record(item: WorkItem) -> dict[str, Any]:
    return {
        "request_hash": item.request_hash,
        "request_class": item.request_class,
        "request_role": item.request_role,
        "input_len": item.input_len,
        "output_len": item.output_len,
        "scheduled_offset_s": item.scheduled_offset_s,
        "prompt_sha256": hashlib.sha256(item.prompt.encode()).hexdigest(),
    }


def trace_fingerprint(items: Iterable[WorkItem]) -> str:
    """Hash the actual prompt trace, not just its shape; never persist prompt text."""
    return hashlib.sha256(_encoded([_trace_record(item) for item in items])).hexdigest()


def build_expanded_workload(tokenizer: Any, workload: str, seed: int, cycles: int) -> list[WorkItem]:
    """Cycle c uses seed+c, with arrivals shifted by c * the base offered period."""
    if workload not in WORKLOAD_PERIOD_S:
        raise ValueError(f"unsupported workload: {workload}")
    if isinstance(cycles, bool) or not isinstance(cycles, int) or cycles < 1:
        raise ValueError("cycles must be a positive integer")
    items = []
    for cycle in range(cycles):
        base = build_workload(tokenizer, workload, seed + cycle)
        if len(base) != REQUESTS_PER_CYCLE[workload]:
            raise ValueError("unexpected base workload size")
        for index, item in enumerate(base):
            identity = [workload, seed, cycle, index, _trace_record(item)]
            items.append(
                replace(
                    item,
                    request_hash=hashlib.sha256(_encoded(identity)).hexdigest(),
                    scheduled_offset_s=item.scheduled_offset_s + cycle * WORKLOAD_PERIOD_S[workload],
                )
            )
    return items


def _positive_seconds(value: str | float) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError("timeout must be finite and positive")
    return number


async def collect_results(
    client: httpx.AsyncClient,
    *,
    base_url: str,
    model: str,
    items: Sequence[WorkItem],
    origin: float,
    timeout_s: float,
) -> tuple[list[RequestMetric], str | None]:
    """Bound the entire arrival schedule; keep completed results in trace order.

    The legacy helper catches HTTP errors but propagates task cancellation. Closing
    its stream on cancellation lets the server's disconnect handler abort work.
    """
    _positive_seconds(timeout_s)
    tasks = [
        asyncio.create_task(run_one(client, base_url=base_url, model=model, item=item, origin=origin))
        for item in items
    ]
    error = None
    try:
        await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout_s)
    except asyncio.TimeoutError:
        error = "measurement_timeout"
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    metrics = []
    for task in tasks:
        if task.cancelled():
            error = error or "request_cancelled"
        elif task.exception() is not None:
            error = error or f"request_exception:{type(task.exception()).__name__}"
        elif isinstance(task.result(), RequestMetric):
            metrics.append(task.result())
        else:
            error = error or "invalid_request_result"
    return metrics, error


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def build_summary(
    args: argparse.Namespace,
    items: Sequence[WorkItem],
    metrics: list[RequestMetric],
    health_before: dict[str, Any],
    health_after: dict[str, Any],
    gpu: dict[str, Any],
    *,
    run_error: str | None = None,
    measurement_wall_time_s: float = 0.0,
) -> dict[str, Any]:
    """Client-only validity, including exact ignore_eos output-token counts."""
    result = summarize(metrics, health_before, health_after, gpu)
    expected = REQUESTS_PER_CYCLE[args.workload] * args.cycles
    reasons = []
    if run_error:
        reasons.append(run_error)
    if not metrics or len(metrics) != expected or len(items) != expected:
        reasons.append("request_count_mismatch")
    expected_by_hash = {item.request_hash: item for item in items}
    hashes = [metric.request_hash for metric in metrics]
    if len(expected_by_hash) != len(items) or len(set(hashes)) != len(hashes):
        reasons.append("duplicate_request_hash")
    if set(hashes) != set(expected_by_hash):
        reasons.append("trace_result_mismatch")
    for metric in metrics:
        item = expected_by_hash.get(metric.request_hash)
        if item and (
            metric.request_class != item.request_class
            or metric.request_role != item.request_role
            or metric.input_len != item.input_len
            or metric.expected_output_tokens != item.output_len
            or metric.scheduled_offset_s != item.scheduled_offset_s
        ):
            reasons.append("request_metadata_mismatch")
        timings = (metric.send_offset_s, metric.end_offset_s, metric.e2e_ms, metric.queue_delay_ms)
        if (
            not all(_finite(value) and value >= 0 for value in timings)
            or not _finite(metric.ttft_ms)
            or metric.ttft_ms < 0
            or not _finite(metric.first_token_offset_s)
            or not metric.send_offset_s <= metric.first_token_offset_s <= metric.end_offset_s
            or metric.end_offset_s <= metric.send_offset_s
            or metric.e2e_ms <= 0
            or (metric.output_tokens > 1 and (not _finite(metric.tpot_ms) or metric.tpot_ms < 0))
        ):
            reasons.append("invalid_request_timing")
        if metric.output_tokens <= 0 or metric.sse_chunks <= 0:
            reasons.append("zero_output")
        if metric.output_tokens != metric.expected_output_tokens:
            reasons.append("output_count_mismatch")
    if result["successful_requests"] != expected or result["errors"]:
        reasons.append("unsuccessful_requests")
    health = result["health"]
    if (
        health["ready_before"] is not True
        or health["ready_after"] is not True
        or health["final_waiting"] != 0
        or health["final_running"] != 0
        or health["failed_delta"] != 0
        or health["cancelled_delta"] != 0
        or health["fatal_error"] is not None
    ):
        reasons.append("unhealthy_or_undrained_server")
    duration = result["duration_s"]
    if not _finite(duration) or duration <= 0:
        reasons.append("invalid_measurement_duration")
    offered_window = WORKLOAD_PERIOD_S[args.workload] * args.cycles
    profiled = bool(getattr(args, "profiled", False))
    deltas = [metric.output_tokens - metric.expected_output_tokens for metric in metrics]
    fingerprint = trace_fingerprint(items)
    result.update(
        {
            "schema_version": SCHEMA_VERSION,
            "experiment": "Prompt6C",
            "run_id": args.run_id,
            "workload": args.workload,
            "policy": args.policy,
            "model": args.model,
            "tokenizer": str(args.tokenizer),
            "base_url": args.base_url,
            "seed": args.seed,
            "trace_seed": args.seed,
            "cycle_seeds": [args.seed + cycle for cycle in range(args.cycles)],
            "cycles": args.cycles,
            "base_period_s": WORKLOAD_PERIOD_S[args.workload],
            "trace_fingerprint": fingerprint,
            "trace_hash": fingerprint,
            "trace_fingerprint_algorithm": "sha256:prompt-and-metadata-v1",
            "expected_requests": expected,
            "actual_requests": len(metrics),
            "missing_requests": max(0, expected - len(metrics)),
            "expected_output_tokens": sum(item.output_len for item in items),
            "actual_output_tokens": sum(metric.output_tokens for metric in metrics),
            "output_count_discrepancies": {
                "requests": sum(delta != 0 for delta in deltas),
                "observed_minus_expected_total": sum(deltas),
                "observed_minus_expected_per_request": deltas,
                "exact_count_required": True,
            },
            "measurement_duration_s": duration,
            "measurement_denominator_s": duration,
            "measurement_denominator": "last_client_end_minus_first_client_send",
            "measurement_wall_time_s": measurement_wall_time_s,
            "offered_window_s": offered_window,
            "offered_rps": expected / offered_window,
            "timeout_s": args.timeout,
            "drain_timeout_s": args.drain_timeout,
            "warmup_requests": 0 if getattr(args, "no_warmup", False) else 4,
            "warmup_excluded": True,
            "scheduler_reset_endpoint": "/v1/scheduler/metrics/reset",
            "profiled": profiled,
            "run_kind": "profiled_diagnostic" if profiled else "diagnostic_dev" if args.cycles == 1 else "performance_candidate",
            "formal_performance_eligible": not profiled and args.cycles > 1,
            "scheduler_valid": None,
            "scheduler_validation": "pending_controller_post_shutdown",
            "validity_scope": "client_only",
            "client_valid": not reasons,
            "valid": not reasons,
            "invalid_reasons": sorted(set(reasons)),
            "run_error": run_error,
            "raw_prompts_stored": False,
            "raw_token_ids_stored": False,
            "backend_input_tokens": None,
            "backend_output_tokens": None,
            "methodology": {
                "ttft_ms": "Send to first non-terminal SSE data frame, including empty content; legacy run_one semantics, not first nonempty text.",
                "output_tokens": "Legacy non-terminal SSE frame count, not audited backend generated-token count; terminal and DONE frames excluded.",
                "input_len": "Synthetic prompt token target before server chat templating/retokenization; not actual backend input count.",
                "input_tokens_per_s": "Sum of synthetic input_len for successful requests divided by measurement_denominator_s.",
                "tpot_ms": "(Client stream end - first non-terminal SSE frame) / (observed SSE frames - 1).",
                "measurement": "End-to-end HTTP client observation, including host scheduling, tokenization, network and streaming; not pure GPU time.",
                "profiled": "Controller-provided diagnostic marker; this runner does not enable steps or torch capture or verify server profiler configuration.",
            },
            "result_arrays": {
                name: [getattr(metric, name) for metric in metrics]
                for name in ("request_hash", "ttft_ms", "tpot_ms", "e2e_ms", "expected_output_tokens", "output_tokens")
            },
        }
    )
    return _json_safe(result)


def _refuse_valid_summary(path: Path) -> None:
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing.get("valid") or existing.get("client_valid") or existing.get("formal_valid"):
            raise FileExistsError(f"refusing to overwrite valid run: {path}")


@contextmanager
def _run_lock(output_dir: Path, run_id: str):
    output_dir.mkdir(parents=True, exist_ok=True)
    # Keep the lock inode: unlinking it could allow two concurrent owners.
    with (output_dir / f".{run_id}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _refuse_valid_summary(output_dir / f"{run_id}.summary.json")
        yield


def _publish_results(
    output_dir: Path, run_id: str, items: Sequence[WorkItem], metrics: list[RequestMetric], summary: dict[str, Any]
) -> None:
    """Caller holds run lock. Summary is the commit marker for the JSONL/summary pair."""
    records_path = output_dir / f"{run_id}.jsonl"
    summary_path = output_dir / f"{run_id}.summary.json"
    _refuse_valid_summary(summary_path)
    positions = {item.request_hash: index for index, item in enumerate(items)}
    rows = []
    for metric in metrics:
        row = asdict(metric)
        index = positions.get(metric.request_hash)
        cycle = index // REQUESTS_PER_CYCLE[summary["workload"]] if index is not None else None
        row.update(
            run_id=run_id,
            policy=summary["policy"],
            cycle=cycle,
            cycle_seed=summary["seed"] + cycle if cycle is not None else None,
            synthetic_input_tokens=metric.input_len,
            backend_input_tokens=None,
            actual_output_tokens=metric.output_tokens,
            backend_output_tokens=None,
            output_count_delta=metric.output_tokens - metric.expected_output_tokens,
        )
        rows.append(_encoded(_json_safe(row)) + b"\n")
    records = b"".join(rows)
    summary.update(records_path=str(records_path), records_sha256=hashlib.sha256(records).hexdigest())
    payloads = (records, _encoded(summary) + b"\n")
    staged = []
    try:
        for path, payload in zip((records_path, summary_path), payloads):
            with tempfile.NamedTemporaryFile(dir=output_dir, prefix=f".{path.name}.", delete=False) as stream:
                staged.append(Path(stream.name))
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
        os.replace(staged[0], records_path)
        os.replace(staged[1], summary_path)
    finally:
        for path in staged:
            path.unlink(missing_ok=True)


def _validate_args(args: argparse.Namespace) -> None:
    _positive_seconds(args.timeout)
    _positive_seconds(args.drain_timeout)
    if args.cycles < 1 or args.workload not in WORKLOADS:
        raise ValueError("positive cycles and a supported workload are required")
    if not args.run_id or args.run_id in {".", ".."} or Path(args.run_id).name != args.run_id:
        raise ValueError("run-id must be a nonempty filename component")
    if not args.policy.strip() or args.gpu_index < 0:
        raise ValueError("policy must be nonempty and gpu-index nonnegative")
    if not Path(args.tokenizer).is_dir():
        raise ValueError("tokenizer must be an existing local directory")
    if not Path(args.model).is_absolute() and not Path(args.model).is_dir():
        raise ValueError("model must be a local path (absolute paths are resolved on the server)")


async def run(args: argparse.Namespace) -> dict[str, Any]:
    """Run once against an already-ready server, persist artifacts, return summary."""
    _validate_args(args)
    output_dir = Path(args.output_dir)
    with _run_lock(output_dir, args.run_id):
        tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer), local_files_only=True)
        items = build_expanded_workload(tokenizer, args.workload, args.seed, args.cycles)
        metrics: list[RequestMetric] = []
        before: dict[str, Any] = {}
        after: dict[str, Any] = {}
        sampler = GpuSampler(args.gpu_index)
        sampler_task = None
        measurement_start = None
        measurement_wall_time = 0.0
        run_error = None
        stage = "health"
        base_url = args.base_url.rstrip("/")
        limits = httpx.Limits(max_connections=64, max_keepalive_connections=64)
        async with httpx.AsyncClient(timeout=httpx.Timeout(args.timeout), limits=limits) as client:
            try:
                before = await asyncio.wait_for(get_health(client, base_url), args.drain_timeout)
                if not before.get("ready"):
                    raise RuntimeError("worker_not_ready")
                await asyncio.wait_for(wait_for_idle(client, base_url, args.drain_timeout), args.drain_timeout)
                stage = "warmup"
                if not getattr(args, "no_warmup", False):
                    await asyncio.wait_for(
                        warm_up(client, base_url=base_url, model=args.model, tokenizer=tokenizer, seed=args.seed + args.cycles + 1000),
                        args.timeout,
                    )
                else:
                    response = await asyncio.wait_for(client.post(f"{base_url}/v1/scheduler/metrics/reset"), args.drain_timeout)
                    response.raise_for_status()
                before = await asyncio.wait_for(get_health(client, base_url), args.drain_timeout)
                if not before.get("ready") or before.get("waiting_count") != 0 or before.get("running_count") != 0:
                    raise RuntimeError("worker_not_idle_after_warmup")
                stage = "measurement"
                sampler_task = asyncio.create_task(sampler.run())
                measurement_start = time.monotonic()
                metrics, run_error = await collect_results(
                    client, base_url=base_url, model=args.model, items=items,
                    origin=measurement_start + 0.05, timeout_s=args.timeout,
                )
            except Exception as exc:
                run_error = f"{stage}:{type(exc).__name__}"
            finally:
                if measurement_start is not None:
                    measurement_wall_time = time.monotonic() - measurement_start
                sampler.stop()
                if sampler_task is not None:
                    try:
                        await asyncio.wait_for(sampler_task, min(1.0, args.drain_timeout))
                    except (Exception, asyncio.CancelledError):
                        pass
            try:
                after = await asyncio.wait_for(wait_for_idle(client, base_url, args.drain_timeout), args.drain_timeout)
            except Exception as exc:
                run_error = run_error or f"drain:{type(exc).__name__}"
                after = {"ready": False, "fatal_error": "drain_failed"}
        summary = build_summary(
            args, items, metrics, before, after, sampler.summary(),
            run_error=run_error, measurement_wall_time_s=measurement_wall_time,
        )
        _publish_results(output_dir, args.run_id, items, metrics, summary)
        return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:1919")
    parser.add_argument("--model", required=True, help="Local model path on the ready server")
    parser.add_argument("--tokenizer", required=True, type=Path, help="Local tokenizer directory; no downloads")
    parser.add_argument("--workload", required=True, choices=WORKLOADS)
    parser.add_argument("--policy", required=True, help="Metadata label only; does not configure the server")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--seed", type=int, default=20260909)
    parser.add_argument("--cycles", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu-index", type=int, required=True)
    parser.add_argument("--timeout", type=float, default=600.0, help="Finite whole-measurement deadline including arrivals; also bounds warmup separately")
    parser.add_argument("--drain-timeout", type=float, default=60.0)
    parser.add_argument("--no-warmup", action="store_true", help="Skip four warmup requests; still reset scheduler metrics/profiler")
    parser.add_argument("--profiled", action="store_true", help="Diagnostic marker; excludes this run from formal performance")
    args = parser.parse_args(argv)
    try:
        _validate_args(args)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main() -> None:
    summary = asyncio.run(run(parse_args()))
    print(json.dumps({"run_id": summary["run_id"], "client_valid": summary["client_valid"], "ttft_p95_ms": summary["ttft_ms"]["p95"]}, sort_keys=True))
    if not summary["client_valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
