import json

import pytest

from benchmark import engine_6c_controller as c


def test_client_subprocess_has_local_source_path(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/existing")
    env = c.client_environment()
    assert env["PYTHONPATH"] == str(c.REPO / "python") + ":/existing"
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"


def test_plan_is_paired_randomized_and_separates_holdout(monkeypatch):
    monkeypatch.setattr(c, "fingerprint", lambda: "fixed")
    dev = c.build_plan("dev")
    holdout = c.build_plan("holdout", "chunk1024")
    assert dev == c.build_plan("dev")
    assert len(dev["runs"]) == 9 and len(holdout["runs"]) == 27
    assert {r["seed"] for r in dev["runs"]}.isdisjoint(r["seed"] for r in holdout["runs"])
    for workload in c.WORKLOADS:
        runs = [r for r in dev["runs"] if r["workload"] == workload]
        assert len({r["seed"] for r in runs}) == 1
    orders = [tuple(r["variant"] for r in holdout["runs"] if r["repeat"] == rep and r["workload"] == "mixed") for rep in (1, 2, 3)]
    assert len(set(orders)) > 1


def test_scoped_container_ownership_fails_closed(monkeypatch):
    calls = []
    def command(args):
        calls.append(args)
        return "\n".join(json.dumps(value) for value in ["exited", c.IMAGE, {}, [], []])
    monkeypatch.setattr(c, "command", command)
    with pytest.raises(RuntimeError, match="ownership"):
        c.inspect_owned()
    assert len(calls) == 1 and calls[0][:4] == ["docker", "container", "inspect", c.CONTAINER]


def test_foreign_gpu_pid_fails_closed(monkeypatch):
    monkeypatch.setattr(c, "gpu_state", lambda: {"pids": {"42", "43"}})
    monkeypatch.setattr(c, "command", lambda args: "PID\n42")
    with pytest.raises(RuntimeError, match="Foreign"):
        c.check_exclusive()


def test_busy_gpu_cannot_start(monkeypatch):
    monkeypatch.setattr(c, "gpu_state", lambda: {"pids": {"42"}, "memory_mib": 4})
    with pytest.raises(RuntimeError, match="compute"):
        c.ensure_idle()


def test_candidate_changes_only_chunk_flag():
    baseline = {"policy": "deadline_aging_v2", "chunk": 512, "run_id": "same"}
    candidate = baseline | {"chunk": 1024}
    assert set(c.cli_args(baseline)) ^ set(c.cli_args(candidate)) == {
        "--max-prefill-chunk-tokens=512", "--max-prefill-chunk-tokens=1024"}


def test_larger_chunk_does_not_bypass_other_validation(monkeypatch):
    monkeypatch.setattr(c, "fingerprint", lambda: "fixed")
    monkeypatch.setattr(c, "validate_run_payload", lambda *args: {"validity_gate": {"client_valid": False}})
    result = c.validate({"policy": "deadline_aging_v2", "chunk": 1024, "variant": "chunk1024", "repeat": 1}, {}, {"step_records": [{"prefill_chunk_size": 1024}]})
    assert result["validity_gate"]["prefill_chunk_respected"]
    assert not result["formal_valid"]


def test_short_output_cannot_pass_formal_gate(monkeypatch):
    monkeypatch.setattr(c, "fingerprint", lambda: "fixed")
    monkeypatch.setattr(c, "validate_run_payload", lambda *args: {"validity_gate": {"client_valid": True}})
    spec = {"policy": "deadline_aging_v2", "chunk": 512, "variant": "v2", "repeat": 1}
    result = c.validate(spec, {}, {"step_records": [], "request_samples": [{"requested_output_tokens": 4, "generated_tokens": 3}]})
    assert not result["formal_valid"]
    assert not result["validity_gate"]["exact_backend_output_lengths"]


@pytest.fixture
def dev_results(monkeypatch, tmp_path):
    def reject_command(*args, **kwargs):
        raise AssertionError("Freeze tests must not invoke external commands")

    monkeypatch.setattr(c, "ROOT", tmp_path)
    monkeypatch.setattr(c, "fingerprint", lambda: "fixed")
    monkeypatch.setattr(c, "command", reject_command)
    manifest = c.build_plan("dev")
    c.atomic_write_json(tmp_path / "dev_manifest.json", manifest)
    paths = {}
    for spec in manifest["runs"]:
        record = {
            "formal_valid": True,
            "config": spec,
            "implementation_fingerprint": manifest["implementation_fingerprint"],
            "trace_fingerprint": f'trace-{spec["workload"]}',
            "ttft_ms": {"p95": {"v2": 100, "chunk1024": 90, "chunk2048": 80}[spec["variant"]]},
            "per_class": {"short": {"ttft_ms": {"p95": 50}}},
            "tpot_ms": {"p95": 10},
            "completed_rps": 8,
            "scheduler": {"starvation_count": 0},
        }
        path = tmp_path / "results/dev" / f'{spec["run_id"]}.summary.json'
        c.atomic_write_json(path, record)
        paths[spec["variant"], spec["workload"]] = path
    return paths


def test_freeze_selects_best_qualifying_candidate(dev_results):
    result = c.freeze_candidate()

    assert result["selected"] == "chunk2048"
    assert result["implementation_fingerprint"] == "fixed"
    assert result["selection_rule"] == c.SELECTION_RULE
    scores = {row["variant"]: row for row in result["scores"]}
    assert scores["chunk1024"]["mean_ttft_p95_ratio"] == pytest.approx(.9)
    assert scores["chunk2048"]["mean_ttft_p95_ratio"] == pytest.approx(.8)
    assert all(row["qualifies"] for row in scores.values())
    assert json.loads((c.ROOT / "frozen_candidate.json").read_text()) == result
    assert c.freeze_candidate() == result


def test_freeze_rejects_trace_mismatch(dev_results):
    path = dev_results["chunk1024", "mixed"]
    record = json.loads(path.read_text())
    record["trace_fingerprint"] = "different-trace"
    c.atomic_write_json(path, record)

    with pytest.raises(ValueError, match="DEV trace mismatch"):
        c.freeze_candidate()

    assert not (c.ROOT / "frozen_candidate.json").exists()


@pytest.mark.parametrize("field", ["implementation_fingerprint", "seed", "server_args"])
def test_freeze_rejects_tampered_result_identity(dev_results, field):
    path = dev_results["chunk2048", "mixed"]
    record = json.loads(path.read_text())
    if field == "implementation_fingerprint":
        record[field] = "different-implementation"
    elif field == "seed":
        record["config"][field] += 1
    else:
        record["config"][field].append("--max-step-tokens=4096")
    c.atomic_write_json(path, record)

    with pytest.raises(ValueError, match="DEV result identity differs from manifest"):
        c.freeze_candidate()

    assert not (c.ROOT / "frozen_candidate.json").exists()


def test_freeze_records_no_qualifying_candidate(dev_results):
    for workload in c.WORKLOADS:
        path = dev_results["chunk1024", workload]
        record = json.loads(path.read_text())
        record["ttft_ms"]["p95"] = 96
        c.atomic_write_json(path, record)
    path = dev_results["chunk2048", "mixed"]
    record = json.loads(path.read_text())
    record["per_class"]["short"]["ttft_ms"]["p95"] = 56
    c.atomic_write_json(path, record)

    result = c.freeze_candidate()

    assert result["selected"] is None
    assert len(result["scores"]) == 2
    assert not any(row["qualifies"] for row in result["scores"])
    assert json.loads((c.ROOT / "frozen_candidate.json").read_text()) == result
    assert c.freeze_candidate() == result
