from __future__ import annotations

import json

import pytest

from benchmark.engine_6c_results import aggregate_results, main


def write_run(root, variant="v2", repeat=1, phase="holdout", value=10.0, **changes):
    run_id = f"{phase}-mixed-{variant}-r{repeat}"
    data = {
        "run_id": run_id, "phase": phase, "variant": variant, "workload": "mixed",
        "repeat": repeat, "trace_fingerprint": f"trace-{repeat}", "formal_valid": True,
        "client_valid": True, "valid": True, "validity_gate": {"client_valid": True},
        "expected_requests": 300, "actual_requests": 300, "requests": 300,
        "completed_rps": value, "goodput_rps": value / 2, "slo_attainment": 0.5,
        "ttft_ms": {"p95": value, "p99": value + 1},
        "tpot_ms": {"p95": value, "p99": value + 1},
        "e2e_ms": {"p95": value, "p99": value + 1},
        "per_class": {"short": {"ttft_ms": {"p95": 4}, "tpot_ms": {"p95": 2}},
                      "long": {"ttft_ms": {"p95": 8}, "tpot_ms": {"p95": 3}}},
        "scheduler": {"starvation_count": 2, "phase_timing": {"prefill_start_to_end_ms": {"p95": 5}},
                      "step_diagnosis": {"steps_with_waiting_prefill": 6, "reason_codes": {"selected": 9}}},
        "gpu": {"samples": 10, "utilization_mean_percent": 70},
        "result_arrays": {"request_hash": ["PRIVATE"]}, "prompt": "PRIVATE",
    }
    data.update(changes)
    path = root / "results" / phase / f"{run_id}.summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return path


def test_all_phases_invalid_and_malformed_runs_remain_visible(tmp_path):
    write_run(tmp_path, phase="diagnostic")
    write_run(tmp_path, phase="dev", formal_valid=False,
              validity_gate={"exact_backend_output_lengths": False}, invalid_reasons=["output_count_mismatch"])
    path = write_run(tmp_path)
    path.write_text("{broken")
    result = aggregate_results(tmp_path)
    assert result["total_runs"] == 3
    assert result["valid_runs"] == 1
    assert result["invalid_runs"] == 2
    invalid = [run for run in result["runs"] if not run["valid"]]
    assert all(run["run_id"] and run["validity_reasons"] for run in invalid)
    assert "gate:exact_backend_output_lengths" in invalid[0]["validity_reasons"]
    assert "output_count_mismatch" in invalid[0]["validity_reasons"]
    assert result["holdout_status"] == "not_final"


def test_compact_whitelist_retains_metrics_without_request_data(tmp_path):
    write_run(tmp_path, phase="diagnostic")
    result = aggregate_results(tmp_path)
    run = result["runs"][0]
    assert run["per_class"]["short"]["ttft_ms"]["p95"] == 4
    assert run["per_class"]["long"]["tpot_ms"]["p95"] == 3
    assert run["scheduler"]["starvation_count"] == 2
    assert run["scheduler"]["phase_timing"]["prefill_start_to_end_ms"]["p95"] == 5
    assert run["scheduler"]["step_diagnosis"]["steps_with_waiting_prefill"] == 6
    assert run["gpu"]["utilization_mean_percent"] == 70
    encoded = json.dumps(result)
    assert "PRIVATE" not in encoded
    assert "result_arrays" not in encoded
    assert "request_hash" not in encoded
    assert result["holdout_status"] == "absent"


def test_three_run_statistics_are_deterministic_run_level_bootstrap(tmp_path):
    for repeat in (1, 2, 3):
        write_run(tmp_path, repeat=repeat, value=float(repeat))
    result = aggregate_results(tmp_path)
    assert result == aggregate_results(tmp_path)
    group = result["holdout_groups"][0]
    assert group["final"]
    stats = group["metrics"]["completed_rps"]
    assert stats["n"] == 3
    assert stats["mean"] == stats["median"] == 2
    assert stats["sample_sd"] == 1
    assert (stats["min"], stats["max"]) == (1, 3)
    assert stats["bootstrap_95_ci_mean"] == pytest.approx([1.2166666666666668, 2.783333333333333])
    assert "low-precision" in group["caution"]
    assert result["methodology"]["significance_claims"] is False


def test_missing_invalid_duplicate_and_nonfinite_groups_are_not_final(tmp_path):
    write_run(tmp_path, variant="missing", repeat=1)
    for repeat in (1, 2, 3):
        write_run(tmp_path, variant="invalid", repeat=repeat, formal_valid=repeat != 2)
        write_run(tmp_path, variant="duplicate", repeat=repeat)
        write_run(tmp_path, variant="nonfinite", repeat=repeat, value=float("nan") if repeat == 3 else 10)
    duplicate = tmp_path / "results/holdout/holdout-mixed-duplicate-r1.summary.json"
    duplicate.with_name("duplicate-extra.summary.json").write_bytes(duplicate.read_bytes())
    result = aggregate_results(tmp_path)
    assert len(result["holdout_groups"]) == 4
    for group in result["holdout_groups"]:
        assert not group["final"]
        assert group["metrics"] is None
        assert group["reasons"]
    json.dumps(result, allow_nan=False)


def test_paired_differences_require_same_repeat_and_trace(tmp_path):
    for repeat in (1, 2, 3):
        write_run(tmp_path, repeat=repeat, value=repeat * 10)
        write_run(tmp_path, variant="chunk1024", repeat=repeat, value=repeat * 10 + 2)
    result = aggregate_results(tmp_path)
    paired = result["paired_candidate_vs_v2"][0]
    assert paired["final"] and paired["n"] == 3
    assert paired["direction"] == "candidate_minus_v2"
    assert paired["metrics"]["completed_rps"]["mean"] == 2
    assert paired["metrics"]["completed_rps"]["bootstrap_95_ci_mean"] == [2, 2]
    write_run(tmp_path, variant="chunk1024", repeat=2, trace_fingerprint="different")
    paired = aggregate_results(tmp_path)["paired_candidate_vs_v2"][0]
    assert paired["status"] == "not_final"
    assert paired["n"] == 2 and paired["metrics"] is None
    assert paired["excluded_pairs"][0]["repeat"] == 2
    assert paired["excluded_pairs"][0]["reasons"] == ["trace_mismatch_or_missing"]


def test_profiled_holdout_cannot_be_formal_and_missing_baseline_is_visible(tmp_path):
    for repeat in (1, 2, 3):
        write_run(tmp_path, variant="chunk2048", repeat=repeat, profiled=True)
    result = aggregate_results(tmp_path)
    assert result["valid_runs"] == 3
    assert not result["holdout_groups"][0]["final"]
    assert "profiled_runs_are_not_formal_performance" in result["holdout_groups"][0]["reasons"]
    assert len(result["paired_candidate_vs_v2"][0]["excluded_pairs"]) == 3


def test_cli_writes_only_generated_artifact_and_preserves_inputs(tmp_path):
    source = write_run(tmp_path, phase="dev")
    original = source.read_bytes()
    before = set(tmp_path.rglob("*"))
    expected = aggregate_results(tmp_path)
    assert set(tmp_path.rglob("*")) == before
    output = tmp_path / "aggregate.json"
    main(["--root", str(tmp_path), "--output", str(output)])
    assert json.loads(output.read_text()) == expected
    assert set(tmp_path.rglob("*")) - before == {output}
    assert source.read_bytes() == original
    with pytest.raises(SystemExit):
        main(["--root", str(tmp_path), "--output", str(source)])
    assert source.read_bytes() == original


def test_preflight_attempt_notes_are_unpooled_and_archives_are_not_parsed(tmp_path):
    for repeat in (1, 2, 3):
        write_run(tmp_path, repeat=repeat)
    before = aggregate_results(tmp_path)
    assert before.pop("preflight_attempts") == []
    for name in ("failed-client-import", "smoke-profile-permissions"):
        archive = tmp_path / name
        archive.mkdir()
        (archive / "archived.summary.json").write_text("Not JSON: do not parse smoke archives")
    after = aggregate_results(tmp_path)
    attempts = after.pop("preflight_attempts")
    assert after == before
    assert [attempt["requests"] for attempt in attempts] == [0, 30]
    assert [attempt["client_valid_requests"] for attempt in attempts] == [0, 30]
    assert [attempt["client_valid"] for attempt in attempts] == [False, True]
    assert all(attempt["pooled"] is False for attempt in attempts)
    assert all("operator_reported" in attempt["metadata_source"] for attempt in attempts)
    assert attempts[0]["outcome"] == "client_import_failed"
    assert attempts[1]["outcome"] == "host_profile_read_permission_failed"
    assert attempts[1]["profile_retained"] is True


@pytest.mark.parametrize("phase", ["diagnostic", "dev", "holdout"])
def test_output_text_hash_comparison_is_identity_paired_and_aggregate_only(tmp_path, phase):
    rows = [
        {"request_hash": "PRIVATE-request-a", "output_hash": "PRIVATE-output-a"},
        {"request_hash": "PRIVATE-request-b", "output_hash": "PRIVATE-output-b"},
    ]
    for variant in ("v2", "chunk1024"):
        path = write_run(tmp_path, phase=phase, variant=variant, requests=2)
        records = rows if variant == "v2" else [
            rows[1] | {"output_hash": "PRIVATE-different-output"}, rows[0],
        ]
        path.with_name(path.name.removesuffix(".summary.json") + ".jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in records)
        )
    write_run(tmp_path, phase=phase, variant="invalid", formal_valid=False)

    result = aggregate_results(tmp_path)

    assert result["output_text_hash_comparisons"] == [{
        "phase": phase, "workload": "mixed", "repeat": 1,
        "variant": "chunk1024", "baseline": "v2", "trace_matched": True,
        "no_token_ids_compared": True, "status": "compared", "reason": None,
        "compared_requests": 2, "matching_requests": 1, "mismatching_requests": 1,
    }]
    assert result["valid_runs"] == 2
    assert "PRIVATE" not in json.dumps(result)
    assert "correctness remains unresolved" in result["methodology"]["output_text_hash_comparison"]


@pytest.mark.parametrize("failure", ["trace_mismatch", "missing_file", "request_mismatch"])
def test_output_text_hash_comparison_reports_unavailable_evidence(tmp_path, failure):
    for variant in ("v2", "chunk1024"):
        trace = "different" if failure == "trace_mismatch" and variant == "chunk1024" else "paired"
        path = write_run(tmp_path, phase="dev", variant=variant, requests=1, trace_fingerprint=trace)
        if failure == "missing_file" and variant == "chunk1024":
            continue
        identity = variant if failure == "request_mismatch" else "PRIVATE-request"
        path.with_name(path.name.removesuffix(".summary.json") + ".jsonl").write_text(
            json.dumps({"request_hash": identity, "output_hash": "PRIVATE-output"}) + "\n"
        )

    result = aggregate_results(tmp_path)
    comparison = result["output_text_hash_comparisons"][0]

    assert comparison["status"] == "unavailable"
    assert comparison["reason"] == {
        "trace_mismatch": "trace_mismatch_or_missing", "missing_file": "missing_jsonl",
        "request_mismatch": "request_identity_mismatch",
    }[failure]
    assert comparison["trace_matched"] is (failure != "trace_mismatch")
    assert comparison["compared_requests"] == 0
    assert comparison["matching_requests"] is None
    assert comparison["mismatching_requests"] is None
    assert comparison["no_token_ids_compared"] is True
    assert result["valid_runs"] == 2
