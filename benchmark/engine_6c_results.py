"""Read-only Prompt6C aggregation; only the CLI writes its generated JSON artifact."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import statistics
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from benchmark.engine_profile_summary import summarize_profile

PHASES = ("diagnostic", "dev", "holdout")
REPEATS = (1, 2, 3)
METRICS = {
    "completed_rps": ("completed_rps",),
    "goodput_rps": ("goodput_rps",),
    **{f"{name}_p{q}": (name, f"p{q}")
       for name in ("ttft_ms", "tpot_ms", "e2e_ms") for q in (95, 99)},
}
PHASE_TIMINGS = (
    "enqueue_to_first_schedule_ms", "enqueue_to_prefill_start_ms",
    "prefill_start_to_end_ms", "prefill_end_to_first_token_ms", "first_token_to_finish_ms",
)
CAUTION = "n=3 independent runs gives low-precision estimates and bootstrap intervals; no significance claims."
PREFLIGHT_ATTEMPTS = (
    {
        "attempt_id": "failed-client-import",
        "requests": 0,
        "client_valid_requests": 0,
        "client_valid": False,
        "outcome": "client_import_failed",
        "profile_retained": None,
    },
    {
        "attempt_id": "smoke-profile-permissions",
        "requests": 30,
        "client_valid_requests": 30,
        "client_valid": True,
        "outcome": "host_profile_read_permission_failed",
        "profile_retained": True,
    },
)


def _dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _numbers(data: Any, names) -> dict:
    data = _dict(data)
    return {name: data[name] if _number(data.get(name)) else None for name in names}


def _distribution(data: Any) -> dict:
    return _numbers(data, ("p50", "p95", "p99", "max"))


def _metric_values(run: dict) -> dict:
    result = {}
    for name, path in METRICS.items():
        value = run
        for key in path:
            value = _dict(value).get(key)
        result[name] = value if _number(value) else None
    return result


def _statistics(values: list[float]) -> dict:
    # With three runs all 3**3 ordered bootstrap resamples fit comfortably in memory.
    means = sorted(statistics.mean(sample) for sample in itertools.product(values, repeat=3))

    def quantile(q: float) -> float:
        position = (len(means) - 1) * q
        lo, hi = math.floor(position), math.ceil(position)
        return means[lo] + (means[hi] - means[lo]) * (position - lo)

    return {
        "n": 3, "median": statistics.median(values), "mean": statistics.mean(values),
        "sample_sd": statistics.stdev(values), "min": min(values), "max": max(values),
        "bootstrap_95_ci_mean": [quantile(0.025), quantile(0.975)],
    }


def _compact(payload: dict, phase: str, source: str, fallback_id: str) -> dict:
    reasons = []
    if payload.get("formal_valid") is not True:
        reasons.append("formal_valid_false_or_pending")
    for key in ("client_valid", "valid"):
        if key in payload and payload[key] is not True:
            reasons.append(f"{key}_false")
    for key, passed in _dict(payload.get("validity_gate")).items():
        if passed is not True:
            reasons.append(f"gate:{key}")
    reasons.extend(reason for reason in payload.get("invalid_reasons", []) if isinstance(reason, str))
    if payload.get("run_error"):
        reasons.append(f"run_error:{payload['run_error']}")
    if payload.get("phase", phase) != phase:
        reasons.append("phase_directory_mismatch")
    trace = payload.get("trace_fingerprint") or payload.get("trace_hash")
    if payload.get("trace_fingerprint") and payload.get("trace_hash") and payload["trace_fingerprint"] != payload["trace_hash"]:
        reasons.append("trace_alias_mismatch")
    config = _dict(payload.get("config"))
    result = {
        "run_id": payload.get("run_id") or fallback_id, "source": source, "phase": phase,
        "workload": payload.get("workload", config.get("workload")),
        "variant": payload.get("variant", config.get("variant")),
        "repeat": payload.get("repeat", config.get("repeat")),
        "seed": payload.get("seed", config.get("seed")),
        "chunk_cap": config.get("chunk"),
        "trace_fingerprint": trace, "valid": not reasons,
        "implementation_fingerprint": payload.get("implementation_fingerprint"),
        "validity_reasons": sorted(set(reasons)), "profiled": payload.get("profiled", False),
    }
    if reasons:
        return result
    result.update(_numbers(payload, ("completed_rps", "goodput_rps", "slo_attainment", "cycles", "measurement_denominator_s")))
    result["counts"] = _numbers(payload, (
        "expected_requests", "actual_requests", "requests", "successful_requests", "errors",
        "expected_output_tokens", "actual_output_tokens", "output_tokens",
    ))
    result["slo"] = _numbers(payload.get("slo"), ("ttft_ms", "tpot_ms", "e2e_ms"))
    for name in ("ttft_ms", "tpot_ms", "e2e_ms", "client_queue_delay_ms"):
        result[name] = _distribution(payload.get(name))
    classes = _dict(payload.get("per_class"))
    result["per_class"] = {
        name: {metric: _distribution(_dict(classes.get(name)).get(metric))
               for metric in ("ttft_ms", "tpot_ms")}
        for name in ("short", "long")
    }
    scheduler = _dict(payload.get("scheduler"))
    result["scheduler"] = _numbers(scheduler, (
        "starvation_count", "token_budget_utilization", "fallback_count", "policy_failure_count",
        "request_sample_count", "step_record_count",
    ))
    result["scheduler"].update(
        decision_latency_us=_distribution(scheduler.get("decision_latency_us")),
        waiting_time_ms=_distribution(scheduler.get("waiting_time_ms")),
        phase_timing={name: _distribution(_dict(scheduler.get("phase_timing")).get(name))
                      for name in PHASE_TIMINGS},
    )
    steps = _dict(scheduler.get("step_diagnosis"))
    result["scheduler"]["step_diagnosis"] = _numbers(steps, (
        "steps_with_waiting_prefill", "steps_without_prefill_while_waiting",
        "decode_only_steps_while_waiting", "max_consecutive_decode_only_steps",
        "chunk_continuation_deferred_count",
    ))
    result["scheduler"]["step_diagnosis"].update(
        dynamic_decode_reserve_ratio=_distribution(steps.get("dynamic_decode_reserve_ratio")),
        reason_codes={key: value for key, value in _dict(steps.get("reason_codes")).items() if _number(value)},
    )
    result["gpu"] = _numbers(payload.get("gpu"), (
        "samples", "utilization_mean_percent", "utilization_max_percent", "memory_mean_mib", "memory_max_mib",
    ))
    for name in ("gpu_before", "gpu_after"):
        result[name] = _numbers(payload.get(name), ("memory_mib", "utilization", "temperature_c", "power_w"))
    return result


def _group(workload: str, variant: str, runs: list[dict]) -> dict:
    reasons = []
    repeats = [run["repeat"] for run in runs]
    if len(runs) != 3 or any(repeats.count(repeat) != 1 for repeat in REPEATS):
        reasons.append("requires_exactly_repeats_1_2_3")
    if any(not run["valid"] for run in runs):
        reasons.append("invalid_runs_present")
    if any(run["profiled"] for run in runs):
        reasons.append("profiled_runs_are_not_formal_performance")
    if any(not isinstance(run["trace_fingerprint"], str) or not run["trace_fingerprint"] for run in runs):
        reasons.append("missing_trace_fingerprint")
    values = [_metric_values(run) for run in runs]
    if any(value is None for row in values for value in row.values()):
        reasons.append("missing_or_nonfinite_metrics")
    final = not reasons
    return {
        "phase": "holdout", "workload": workload, "variant": variant,
        "run_ids": [run["run_id"] for run in runs], "n": len(runs),
        "valid_n": sum(run["valid"] for run in runs), "expected_repeats": list(REPEATS),
        "observed_repeats": repeats, "final": final,
        "status": "final" if final else "not_final", "reasons": reasons,
        "metrics": {name: _statistics([row[name] for row in values]) for name in METRICS} if final else None,
        "caution": CAUTION,
    }


def _paired(workload: str, candidate: str, candidate_runs: list[dict], baseline_runs: list[dict]) -> dict:
    pairs, excluded = [], []
    for repeat in REPEATS:
        left = [run for run in candidate_runs if run["repeat"] == repeat]
        right = [run for run in baseline_runs if run["repeat"] == repeat]
        reasons = []
        if len(left) != 1 or len(right) != 1:
            reasons.append("missing_or_duplicate_repeat")
        elif not left[0]["valid"] or not right[0]["valid"]:
            reasons.append("invalid_pair_member")
        elif left[0]["profiled"] or right[0]["profiled"]:
            reasons.append("profiled_pair_member")
        elif not left[0]["trace_fingerprint"] or left[0]["trace_fingerprint"] != right[0]["trace_fingerprint"]:
            reasons.append("trace_mismatch_or_missing")
        else:
            a, b = _metric_values(left[0]), _metric_values(right[0])
            if any(a[name] is None or b[name] is None for name in METRICS):
                reasons.append("missing_or_nonfinite_metrics")
        if reasons:
            excluded.append({"repeat": repeat, "candidate_run_ids": [run["run_id"] for run in left],
                             "baseline_run_ids": [run["run_id"] for run in right], "reasons": reasons})
        else:
            pairs.append({"repeat": repeat, "candidate_run_id": left[0]["run_id"],
                          "baseline_run_id": right[0]["run_id"],
                          "differences": {name: a[name] - b[name] for name in METRICS}})
    final = len(pairs) == 3 and len(candidate_runs) == len(baseline_runs) == 3
    return {
        "workload": workload, "candidate": candidate, "baseline": "v2", "direction": "candidate_minus_v2",
        "n": len(pairs), "final": final, "status": "final" if final else "not_final",
        "pairs": pairs, "excluded_pairs": excluded,
        "reasons": [] if final else ["requires_exactly_three_valid_trace_matched_pairs"],
        "metrics": {name: _statistics([pair["differences"][name] for pair in pairs]) for name in METRICS} if final else None,
        "caution": CAUTION,
    }


def _output_text_comparisons(root: Path, runs: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for run in runs:
        if run["valid"]:
            grouped[run["phase"], run["workload"], run["repeat"]].append(run)

    def outputs(run: dict) -> dict[str, str]:
        summary = root / run["source"]
        path = summary.with_name(summary.name.removesuffix(".summary.json") + ".jsonl")
        values = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = _dict(json.loads(line))
            identity, output = row.get("request_hash"), row.get("output_hash")
            if not isinstance(identity, str) or not identity or identity in values:
                raise ValueError("missing_or_duplicate_request_identity")
            if not isinstance(output, str) or not output:
                raise ValueError("missing_output_hash")
            values[identity] = output
        expected = _dict(run.get("counts")).get("requests")
        if not values or (expected is not None and len(values) != expected):
            raise ValueError("request_count_mismatch")
        return values

    comparisons = []
    for (phase, workload, repeat), members in grouped.items():
        baselines = [run for run in members if run["variant"] == "v2"]
        for candidate in members:
            if candidate["variant"] == "v2":
                continue
            trace_matched = bool(
                len(baselines) == 1 and candidate["trace_fingerprint"]
                and candidate["trace_fingerprint"] == baselines[0]["trace_fingerprint"]
            )
            comparison = {
                "phase": phase, "workload": workload, "repeat": repeat,
                "variant": candidate["variant"], "baseline": "v2",
                "trace_matched": trace_matched, "no_token_ids_compared": True,
                "status": "unavailable", "reason": None,
                "compared_requests": 0, "matching_requests": None, "mismatching_requests": None,
            }
            comparisons.append(comparison)
            if len(baselines) != 1 or sum(run["variant"] == candidate["variant"] for run in members) != 1:
                comparison["reason"] = "missing_or_duplicate_pair_member"
                continue
            if not trace_matched:
                comparison["reason"] = "trace_mismatch_or_missing"
                continue
            try:
                baseline_outputs, candidate_outputs = outputs(baselines[0]), outputs(candidate)
            except FileNotFoundError:
                comparison["reason"] = "missing_jsonl"
                continue
            except (OSError, UnicodeError, ValueError, TypeError):
                comparison["reason"] = "unreadable_or_invalid_jsonl"
                continue
            if baseline_outputs.keys() != candidate_outputs.keys():
                comparison["reason"] = "request_identity_mismatch"
                continue
            count = len(baseline_outputs)
            matches = sum(candidate_outputs[key] == value for key, value in baseline_outputs.items())
            comparison.update(status="compared", compared_requests=count,
                              matching_requests=matches, mismatching_requests=count - matches)
    return comparisons


def aggregate_results(root: Path) -> dict:
    """Pure, deterministic aggregation of existing summaries; never modifies inputs."""
    root = Path(root)
    runs = []
    for phase in PHASES:
        for path in sorted((root / "results" / phase).glob("*.summary.json")):
            source = str(path.relative_to(root))
            fallback_id = path.name.removesuffix(".summary.json")
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("summary must be an object")
                record = _compact(payload, phase, source, fallback_id)
            except (OSError, UnicodeError, ValueError, TypeError) as exc:
                record = {"run_id": fallback_id, "source": source, "phase": phase,
                          "workload": None, "variant": None, "repeat": None,
                          "trace_fingerprint": None, "profiled": False, "valid": False,
                          "validity_reasons": [f"unreadable_summary:{type(exc).__name__}"]}
            runs.append(record)
    grouped = defaultdict(list)
    for run in runs:
        if run["phase"] == "holdout" and isinstance(run["workload"], str) and isinstance(run["variant"], str):
            grouped[run["workload"], run["variant"]].append(run)
    groups = [_group(workload, variant, records) for (workload, variant), records in sorted(grouped.items())]
    paired = [
        _paired(workload, variant, records, grouped.get((workload, "v2"), []))
        for (workload, variant), records in sorted(grouped.items())
        if variant not in {"upstream", "v1", "v2"}
    ]
    ungrouped = [run["run_id"] for run in runs if run["phase"] == "holdout"
                 and (not isinstance(run["workload"], str) or not isinstance(run["variant"], str))]
    profiles = []
    for run in runs:
        if run["phase"] != "diagnostic" or not run["valid"]:
            continue
        step_path = root / "profiles" / f'{run["run_id"]}.steps.json'
        trace_path = root / "profiles" / f'{run["run_id"]}.trace.json'
        if not step_path.exists() and not trace_path.exists():
            continue
        try:
            profile = summarize_profile(json.loads(step_path.read_text()), json.loads(trace_path.read_text()))
        except (OSError, ValueError) as exc:
            profile = {"error": type(exc).__name__}
        profiles.append({"run_id": run["run_id"], "workload": run["workload"], "variant": run["variant"], **profile})
    return {
        "schema_version": 1, "experiment": "Prompt6C", "runs": runs,
        "candidate_selection": (
            json.loads((root / "frozen_candidate.json").read_text())
            if (root / "frozen_candidate.json").is_file() else None
        ),
        "cleanup": {
            phase: json.loads(path.read_text())
            for phase in PHASES
            if (path := root / f"{phase}_cleanup.json").is_file()
        },
        "profiles": profiles,
        "output_text_hash_comparisons": _output_text_comparisons(root, runs),
        "preflight_attempts": [
            {
                **attempt,
                "archive_path": attempt["attempt_id"],
                "metadata_source": "operator_reported; archive contents not parsed",
                "pooled": False,
                "exclusion_reason": "preflight_smoke_attempt; excluded from run totals and all statistics",
            }
            for attempt in PREFLIGHT_ATTEMPTS
            if (root / attempt["attempt_id"]).is_dir()
        ],
        "total_runs": len(runs), "valid_runs": sum(run["valid"] for run in runs),
        "invalid_runs": sum(not run["valid"] for run in runs),
        "holdout_groups": groups, "paired_candidate_vs_v2": paired,
        "ungrouped_holdout_run_ids": ungrouped,
        "holdout_status": "absent" if not any(run["phase"] == "holdout" for run in runs)
        else "final" if groups and not ungrouped and all(group["final"] for group in groups + paired) else "not_final",
        "methodology": {
            "unit": "run, not request", "expected_repeats": list(REPEATS),
            "bootstrap": "Exact enumeration of 27 ordered size-3 resamples with replacement; percentile 95% CI of mean, linear quantiles.",
            "sample_sd": "Sample standard deviation, denominator n-1.",
            "scope": "Existing summaries only; absent workload/variant groups are not invented and overall matrix completeness is not certified.",
            "caution": CAUTION, "significance_claims": False,
            "output_text_hash_comparison": (
                "Diagnostic comparison of decoded output text hashes for VALID runs paired against v2 "
                "within phase/workload/repeat. Only aggregate counts are exported; no token IDs are compared. "
                "Semantic/bitwise correctness remains unresolved; no mismatch cause is inferred. "
                "Exact output length is the output-correctness gate, not proof of text or token equivalence. "
                "Hash mismatches and unavailable comparisons do not change run validity."
            ),
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    source_dirs = {(args.root / "results" / phase).resolve() for phase in PHASES}
    if output.parent in source_dirs and output.name.endswith(".summary.json"):
        parser.error("output must not replace or masquerade as a source run summary")
    payload = json.dumps(aggregate_results(args.root), indent=2, sort_keys=True, allow_nan=False) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent,
                                         prefix=f".{output.name}.", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
