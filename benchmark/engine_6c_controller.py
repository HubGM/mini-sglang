"""Bounded Prompt 6C runs in the existing, explicitly owned GPU container."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import shlex
import signal
import statistics
import subprocess
import sys
import time

import httpx

from benchmark.deadline_v2_matrix import atomic_write_json, validate_run_payload

CONTAINER = "llm-servelab-engine-6br2"
IMAGE = "sha256:6e0b9f24bcf75cbe3ea72f22340eb9e85838220f3453a9044f419120e5ce79c6"
REPO = Path("/lfs1/users/chyan/mini-sglang-engine-lab")
MODEL = Path("/lfs1/users/chyan/models/Qwen3-8B")
ROOT = Path("/lfs1/users/chyan/mini-sglang-engine-lab-runtime-6br2/prompt-6c")
GPU = "9"
PORT = 19176
URL = f"http://127.0.0.1:{PORT}"
WORKLOADS = ("mixed", "long-prefill-interference", "starvation-stress")
CONFIGS = {
    "upstream": {"policy": "upstream_default", "chunk": 512},
    "v1": {"policy": "deadline_aging_v1", "chunk": 512},
    "v2": {"policy": "deadline_aging_v2", "chunk": 512},
    "chunk1024": {"policy": "deadline_aging_v2", "chunk": 1024},
    "chunk2048": {"policy": "deadline_aging_v2", "chunk": 2048},
}
SELECTION_RULE = {
    "minimum_mean_ttft_p95_improvement": .05,
    "maximum_short_ttft_p95_ratio": 1.10,
    "maximum_tpot_p95_ratio": 1.10,
    "minimum_completed_rps_ratio": .98,
    "starvation_count_must_not_increase": True,
}


def command(args: list[str], *, timeout: float = 30) -> str:
    return subprocess.check_output(args, text=True, timeout=timeout).strip()


def client_environment() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO / "python") + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def inspect_owned() -> dict:
    # Query only explicitly scoped fields; never print Docker environment values.
    fmt = '{{json .State.Status}}\n{{json .Image}}\n{{json .Config.Labels}}\n{{json .HostConfig.DeviceRequests}}\n{{json .Mounts}}'
    values = [json.loads(line) for line in command([
        "docker", "container", "inspect", CONTAINER, "--format", fmt
    ]).splitlines()]
    status, image, labels, devices, mounts = values
    require(image == IMAGE, "Existing container image differs")
    require(all((labels or {}).get(k) == v for k, v in {
        "com.llm-servelab.project": "LLM-ServeLab",
        "com.llm-servelab.owner": "chyan",
        "com.llm-servelab.stage": "prompt-6br2",
    }.items()), "Container ownership not confirmed")
    require(bool(devices) and len(devices) == 1 and devices[0].get("DeviceIDs") == [GPU], "Unexpected GPU assignment")
    binds = {m["Destination"]: (m["Source"], m["RW"]) for m in mounts}
    require(binds.get("/workspace/engine-lab") == (str(REPO), False), "Unexpected source mount")
    require(binds.get("/models/Qwen3-8B") == (str(MODEL), False), "Unexpected model mount")
    require(binds.get("/runtime") == (str(ROOT.parent), True), "Unexpected runtime mount")
    return {"status": status, "image": image, "gpu": GPU}


def gpu_state() -> dict:
    values = command(["nvidia-smi", "-i", GPU,
        "--query-gpu=memory.used,utilization.gpu,temperature.gpu,power.draw",
        "--format=csv,noheader,nounits"]).split(",")
    pids = command(["nvidia-smi", "-i", GPU,
        "--query-compute-apps=pid", "--format=csv,noheader,nounits"])
    return dict(zip(("memory_mib", "utilization", "temperature_c", "power_w"),
                    map(float, values))) | {"pids": set(pids.split())}


def ensure_idle() -> dict:
    state = gpu_state()
    require(not state["pids"], "GPU 9 has compute processes; refusing use")
    require(state["memory_mib"] <= 8, "GPU 9 is not idle")
    return {k: v for k, v in state.items() if k != "pids"}


def check_exclusive() -> None:
    gpu_pids = gpu_state()["pids"]
    if not gpu_pids:
        return
    rows = command(["docker", "top", CONTAINER, "-eo", "pid"]).splitlines()[1:]
    if gpu_pids - {row.strip() for row in rows}:
        raise RuntimeError("Foreign GPU process detected; stopping only project worker")


def fingerprint() -> str:
    digest = hashlib.sha256()
    paths = sorted((REPO / "python/minisgl").rglob("*.py"))
    paths += [REPO / "benchmark" / name for name in (
        "engine_profile_experiment.py", "engine_6c_controller.py",
        "deadline_experiment.py", "deadline_v2_matrix.py")]
    for path in paths:
        digest.update(str(path.relative_to(REPO)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def build_plan(phase: str, selected: str | None = None) -> dict:
    runs = []
    repeats = (1, 2, 3) if phase == "holdout" else (1,)
    base = {"diagnostic": 202612100, "dev": 202612200, "holdout": 202612300}[phase]
    variants = (["upstream", "v1", "v2"] if phase == "diagnostic" else
                ["v2", "chunk1024", "chunk2048"] if phase == "dev" else
                ["upstream", "v2", selected])
    require(all(v in CONFIGS for v in variants), "Unknown experiment variant")
    workloads = WORKLOADS[:2] if phase == "diagnostic" else WORKLOADS
    for repeat in repeats:
        for wi, workload in enumerate(workloads):
            order = list(variants)
            random.Random(base + 100 * repeat + wi).shuffle(order)
            for variant in order:
                runs.append({"run_id": f"{phase}-{workload}-{variant}-r{repeat}",
                    "workload": workload, "variant": variant, "repeat": repeat,
                    "seed": base * 100 + repeat * 1000, "cycles": 10 if phase == "holdout" else 1,
                    **CONFIGS[variant]})
                runs[-1]["server_args"] = cli_args(runs[-1])
    return {"phase": phase, "implementation_fingerprint": fingerprint(),
            "gpu": GPU, "image": IMAGE, "runs": runs,
            "slo": {"ttft_ms": 200, "tpot_ms": 50, "e2e_ms": 1200},
            "starvation_ms": 400, "selected": selected,
            "selection_rule": SELECTION_RULE, "measurement_version": "6c-exact-output-v1"}


def freeze_candidate() -> dict:
    manifest = json.loads((ROOT / "dev_manifest.json").read_text())
    if manifest != build_plan("dev"):
        raise ValueError("DEV implementation or selection rule changed")
    records = {}
    for spec in manifest["runs"]:
        record = json.loads((ROOT / "results/dev" / f'{spec["run_id"]}.summary.json').read_text())
        if not record.get("formal_valid"):
            raise ValueError("Every DEV run must be VALID before selection")
        if record.get("config") != spec or record.get("implementation_fingerprint") != manifest["implementation_fingerprint"]:
            raise ValueError("DEV result identity differs from manifest")
        records[spec["variant"], spec["workload"]] = record
    scores = []
    for variant in ("chunk1024", "chunk2048"):
        checks, ratios = [], []
        for workload in WORKLOADS:
            baseline, candidate = records["v2", workload], records[variant, workload]
            if candidate["trace_fingerprint"] != baseline["trace_fingerprint"]:
                raise ValueError("DEV trace mismatch")
            ratios.append(candidate["ttft_ms"]["p95"] / baseline["ttft_ms"]["p95"])
            checks.extend([
                candidate["per_class"]["short"]["ttft_ms"]["p95"] <=
                1.10 * baseline["per_class"]["short"]["ttft_ms"]["p95"],
                candidate["tpot_ms"]["p95"] <= 1.10 * baseline["tpot_ms"]["p95"],
                candidate["completed_rps"] >= .98 * baseline["completed_rps"],
                candidate["scheduler"]["starvation_count"] <= baseline["scheduler"]["starvation_count"],
            ])
        score = statistics.mean(ratios)
        scores.append({"variant": variant, "mean_ttft_p95_ratio": score,
                       "qualifies": all(checks) and score <= .95})
    qualified = [row for row in scores if row["qualifies"]]
    result = {"implementation_fingerprint": fingerprint(), "selection_rule": SELECTION_RULE,
              "selected": min(qualified, key=lambda row: row["mean_ttft_p95_ratio"])["variant"] if qualified else None,
              "scores": scores}
    path = ROOT / "frozen_candidate.json"
    if path.exists() and json.loads(path.read_text()) != result:
        raise ValueError("Refusing to overwrite frozen selection")
    atomic_write_json(path, result)
    return result


def cli_args(spec: dict) -> list[str]:
    v1 = spec["policy"] == "deadline_aging_v1"
    flags = {
        "model-path": "/models/Qwen3-8B", "host": "127.0.0.1", "port": PORT,
        "memory-ratio": .75, "max-running-requests": 64,
        "max-extend-length": 4096, "cuda-graph-max-bs": 32,
        "attention-backend": "fi", "cache-type": "radix",
        "scheduling-policy": spec["policy"], "max-step-tokens": 2048,
        "max-prefill-chunk-tokens": spec["chunk"], "decode-reserve-ratio": .5,
        "default-ttft-deadline-ms": 200, "default-tpot-deadline-ms": 50,
        "default-e2e-deadline-ms": 1200, "max-wait-ms": 400,
        "aging-start-ms": 100, "aging-rate": 1, "starvation-threshold-ms": 400,
        "scheduler-request-sample-rate": 1, "scheduler-max-step-records": 10000,
        "max-consecutive-prefill-steps": 1 if v1 else 2,
        "min-prefill-budget-per-step": 256 if v1 else 512,
        "max-decode-only-steps": 2 if v1 else 1,
        "prefill-urgent-threshold-ms": 150 if v1 else 100,
        "hard-max-wait-ms": 300 if v1 else 250,
        "min-decode-reserve-ratio": .25 if v1 else .2,
        "max-decode-reserve-ratio": .65 if v1 else .6,
        "scheduler-metrics-path": f'/runtime/prompt-6c/scheduler/{spec["run_id"]}.json',
    }
    return [f"--{k}={v}" for k, v in flags.items()]


def stop_server() -> None:
    inspect_owned()
    command(["docker", "exec", CONTAINER, "bash", "-lc", r'''
pid_file=/runtime/prompt-6c/server.pid
[[ -s "$pid_file" ]] || exit 0
pid="$(<"$pid_file")"
[[ "$pid" =~ ^[0-9]+$ ]] || exit 1
[[ -r "/proc/$pid/cmdline" ]] || exit 0
command="$(tr '\0' ' ' < "/proc/$pid/cmdline")"
[[ "$command" == *"python -m minisgl"* && "$command" == *"19176"* ]] || exit 1
kill -INT -- "-$pid"
for _ in $(seq 1 180); do
  [[ -d "/proc/$pid" ]] || exit 0
  state="$(sed -n 's/^State:[[:space:]]*\([^[:space:]]*\).*/\1/p' "/proc/$pid/status" 2>/dev/null)"
  [[ "$state" == Z ]] && exit 0
  sleep 0.5
done
exit 2
'''], timeout=100)


def start_server(spec: dict, profiled: bool) -> None:
    ensure_idle()
    env = ["env", "PYTHONDONTWRITEBYTECODE=1", "PYTHONPATH=/workspace/engine-lab/python"]
    if profiled:
        env += [f'MINISGL_STEP_PROFILE_PATH=/runtime/prompt-6c/profiles/{spec["run_id"]}.steps.json',
                f'MINISGL_TORCH_TRACE_PATH=/runtime/prompt-6c/profiles/{spec["run_id"]}.trace.json']
    invocation = shlex.join([*env, "python", "-m", "minisgl", *cli_args(spec)])
    logfile = shlex.quote(f'/runtime/prompt-6c/logs/{spec["run_id"]}.log')
    script = f'nohup setsid {invocation} > {logfile} 2>&1 < /dev/null &\nprintf "%s\\n" "$!" > /runtime/prompt-6c/server.pid'
    command(["docker", "exec", CONTAINER, "bash", "-lc", script])
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline:
        check_exclusive()
        try:
            response = httpx.get(f"{URL}/health", timeout=2)
            if response.status_code == 200 and response.json().get("ready"):
                return
        except httpx.HTTPError:
            pass
        time.sleep(1)
    raise TimeoutError("Worker not ready within 240 seconds")


def validate(spec: dict, result: dict, scheduler: dict) -> dict:
    # Keep old R2 validation frozen. 6C candidates have an explicitly larger cap.
    result = validate_run_payload(result, scheduler, spec["policy"])
    result["validity_gate"]["prefill_chunk_respected"] = (
        spec["policy"] == "upstream_default" or all(
            s["prefill_chunk_size"] <= spec["chunk"] for s in scheduler["step_records"]
        )
    )
    samples = scheduler.get("request_samples", [])
    result["validity_gate"]["exact_backend_output_lengths"] = bool(samples) and all(
        isinstance(row.get("requested_output_tokens"), int)
        and row["requested_output_tokens"] > 0
        and row.get("generated_tokens") == row["requested_output_tokens"]
        for row in samples
    )
    result["formal_valid"] = all(result["validity_gate"].values())
    result.update(variant=spec["variant"], repeat=spec["repeat"], config=spec,
                  implementation_fingerprint=fingerprint())
    return result


def run_one(spec: dict, phase: str) -> dict:
    out = ROOT / "results" / phase
    path = out / f'{spec["run_id"]}.summary.json'
    if path.exists():
        previous = json.loads(path.read_text())
        if previous.get("formal_valid"):
            require(previous.get("config") == spec and previous.get("implementation_fingerprint") == fingerprint(), "VALID result identity mismatch")
            print(f'SKIP VALID {spec["run_id"]}', flush=True)
            return previous
        raise RuntimeError(f"Incomplete run retained at {path}; review before retry")
    for p in (ROOT / "scheduler" / f'{spec["run_id"]}.json',
              ROOT / "logs" / f'{spec["run_id"]}.log'):
        if p.exists():
            raise RuntimeError(f"Prior run artifact retained: {p}")
    before = ensure_idle()
    print(f'START {spec["run_id"]} cycles={spec["cycles"]}', flush=True)
    started = False
    try:
        started = True
        start_server(spec, phase == "diagnostic")
        args = [sys.executable, "-m", "benchmark.engine_profile_experiment",
            "--base-url", URL, "--model", "/models/Qwen3-8B", "--tokenizer", str(MODEL),
            "--workload", spec["workload"], "--policy", spec["policy"],
            "--run-id", spec["run_id"], "--seed", str(spec["seed"]),
            "--cycles", str(spec["cycles"]), "--output-dir", str(out), "--gpu-index", GPU]
        if phase == "diagnostic":
            args.append("--profiled")
        with (ROOT / "logs" / f'{spec["run_id"]}.client.log').open("w") as log:
            process = subprocess.Popen(args, cwd=REPO, env=client_environment(), stdout=log, stderr=subprocess.STDOUT)
            try:
                deadline = time.monotonic() + 600
                while process.poll() is None:
                    check_exclusive()
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Bounded experiment timeout")
                    time.sleep(1)
                if process.returncode:
                    raise RuntimeError(f"Client failed: {spec['run_id']}; see owned client log")
            finally:
                if process.poll() is None:
                    process.terminate()
                    process.wait(timeout=15)
    finally:
        if started:
            stop_server()
    deadline = time.monotonic() + 90
    while gpu_state()["pids"]:
        check_exclusive()
        if time.monotonic() > deadline:
            raise TimeoutError("Worker GPU allocation did not release")
        time.sleep(1)
    result = validate(spec, json.loads(path.read_text()), json.loads(
        (ROOT / "scheduler" / f'{spec["run_id"]}.json').read_text()))
    if phase == "diagnostic":
        profile = json.loads((ROOT / "profiles" / f'{spec["run_id"]}.steps.json').read_text())
        trace = json.loads((ROOT / "profiles" / f'{spec["run_id"]}.trace.json').read_text())
        result["validity_gate"]["gpu_profile_available"] = (
            profile["trace"]["status"] == "exported"
            and not profile["errors"] and not profile["dropped_steps"]
            and bool(profile["records"])
            and all(row["gpu_timing_status"] == "ready" for row in profile["records"])
            and any(event.get("cat") == "kernel" for event in trace.get("traceEvents", []))
        )
        result["formal_valid"] = all(result["validity_gate"].values())
    result["gpu_before"] = before
    result["gpu_after"] = ensure_idle()
    result["phase"] = phase
    atomic_write_json(path, result)
    print(json.dumps({k: result[k] for k in ("run_id", "formal_valid", "completed_rps", "ttft_ms", "tpot_ms")}), flush=True)
    if not result["formal_valid"]:
        raise RuntimeError("Run failed validity gate")
    time.sleep(3)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("diagnostic", "dev", "holdout"), required=True)
    parser.add_argument("--selected", choices=("chunk1024", "chunk2048"))
    parser.add_argument("--max-runs", type=int, default=0)
    args = parser.parse_args()
    if args.phase == "holdout" and not args.selected:
        parser.error("HOLDOUT requires a DEV-selected frozen candidate")
    if args.phase == "holdout":
        frozen = json.loads((ROOT / "frozen_candidate.json").read_text())
        if frozen["selected"] != args.selected or frozen["implementation_fingerprint"] != fingerprint():
            raise ValueError("Candidate or implementation differs from frozen DEV selection")
    for directory in ("logs", "scheduler", "profiles", "results"):
        (ROOT / directory).mkdir(parents=True, exist_ok=True)
    with (ROOT / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = build_plan(args.phase, args.selected)
        manifest = ROOT / f"{args.phase}_manifest.json"
        if manifest.exists():
            require(json.loads(manifest.read_text()) == plan, "Frozen manifest mismatch")
        else:
            atomic_write_json(manifest, plan)
        metadata = inspect_owned()
        require(metadata["status"] == "exited", "Refusing to take over a running container")
        idle = ensure_idle()
        subprocess.run([sys.executable, "-c", "import benchmark.engine_profile_experiment"],
                       cwd=REPO, env=client_environment(), check=True, timeout=30)
        # An existing listener could belong to somebody else.
        import socket
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", PORT))
        touched = False
        for signum in (signal.SIGTERM, signal.SIGINT):
            signal.signal(signum, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        try:
            touched = True
            command(["docker", "start", CONTAINER])
            for index, spec in enumerate(plan["runs"], 1):
                run_one(spec, args.phase)
                if args.max_runs and index >= args.max_runs:
                    break
        finally:
            if touched:
                # Finish bounded cleanup even if Ctrl+C is pressed a second time.
                signal.signal(signal.SIGINT, signal.SIG_IGN)
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
                state = inspect_owned()
                if state["status"] == "running":
                    command(["docker", "stop", "-t", "60", CONTAINER], timeout=90)
                final = gpu_state()
                atomic_write_json(ROOT / f"{args.phase}_cleanup.json", {
                    "container": CONTAINER, "status": inspect_owned()["status"],
                    "gpu": GPU, "initial_idle": idle,
                    "gpu_after": {k: v for k, v in final.items() if k != "pids"},
                    "no_compute_processes": not final["pids"],
                    "other_docker_objects_modified": False,
                })
                final_status = inspect_owned()["status"]
                released = not final["pids"] and final["memory_mib"] <= 8
                print(f"CLEANUP: status={final_status}; GPU idle={released}", flush=True)
                if final_status != "exited":
                    raise RuntimeError("Owned container did not exit; manual inspection required")
        if args.phase == "dev" and not args.max_runs:
            print(json.dumps(freeze_candidate()), flush=True)


if __name__ == "__main__":
    main()
