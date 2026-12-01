# Prompt 6C: Correctness, Timeline Attribution, and Chunk-Size Ablation

## Scope

This experiment starts from `21971e6` on `feature/deadline-token-scheduler`.
It does not modify the archived Prompt 6B-R2 measurements or their frozen config.
All new policies use the same correctness fixes. They are not numerically
interchangeable with the earlier, potentially shortened-output measurements.

Two issues found before GPU experiments must be covered by CPU regression tests:

- Overlap dispatch advances device length before the previous output is delivered.
  Completion must use delivered host length, not the next in-flight device length.
- An unadmittable new request must not block a previously allocated chunked
  continuation indefinitely when no decode can release resources.

The `min_prefill_budget_per_step` setting currently does not affect v2's computed
prefill budget. Keep it fixed; do not attribute improvements to that parameter.
First-admission starvation is not a guarantee about continuation waiting or TTFT.

## Preregistered Sequence

1. CPU regression suite and source/ownership checks.
2. Six diagnostic runs: upstream/v1/v2, mixed and long-prefill interference.
   Record CPU scheduling, CUDA event forward spans, host observation/sync timing,
   and bounded CPU/CUDA Chrome traces. Profiling results are not performance wins.
3. Nine DEV runs: v2 with chunk caps 512, 1024, 2048; three workloads.
   The only tuned setting is the chunk cap. Each run starts a fresh server and
   receives the same four warmup requests, excluded from statistics.
4. Freeze a candidate using the rule below. If none qualifies, stop rather than
   change the rule after seeing results.
5. Only for a qualifying candidate: upstream/v2/selected, three workloads,
   three new paired repeats, ten workload cycles per run, profiling disabled.

Workloads: mixed (8 offered RPS), long-prefill-interference (10 offered RPS),
starvation-stress (40 arrivals per 2.88-second cycle). These are controlled
synthetic workloads, not production traces or hardware-capacity measurements.
Expand each cycle with a new prompt seed, disjoint repeat seed ranges, matching
trace hashes across variants, and deterministic randomized order within blocks.
Recover three seconds between runs, in addition to model startup and warmup.

DEV selection requires, for every workload relative to repaired v2/512:

- Short-request TTFT p95 and overall TPOT p95 no more than 10% worse.
- Completed RPS at least 98% of baseline.
- First-admission starvation count does not increase.
- Mean of per-workload TTFT p95 ratios improves by at least 5%.

Among qualifying candidates choose the lowest mean TTFT p95 ratio. This is a
small screening experiment, not proof of improvement. HOLDOUT must separately
report every repeat and paired differences; three repeats give limited precision.

## Measurement and Validity

- `ignore_eos=True`: every successful request must deliver exactly its requested
  output count. Client and scheduler counts must also reconcile.
- Record failure, cancellation, drain, policy fallback, telemetry truncation,
  budget/chunk violations, and missing phase timestamps. Any violation is INVALID.
- Compare TTFT/TPOT/E2E by request class and overall; report client queue delay,
  completion throughput, SLO goodput, first-admission starvation and prefill span.
- Throughput denominator is last client completion minus first client send;
  offered RPS uses the full designed arrival window. Do not label offered-limited
  throughput as maximum model capacity.
- Host dispatch-to-observation wall time is not GPU service time. CUDA event
  forward spans cover model work, sampling and output copy, potentially including
  GPU idle periods while the host enqueues work. Kernel-union timing comes from
  the profiler trace and must be labeled separately.
- No additional per-step CUDA synchronization is introduced. Profiled latency
  must not be pooled with unprofiled measurement latency.

## Safety and Artifacts

Reuse only `llm-servelab-engine-6br2` after exact image, ownership labels, read-only
source/model mounts and GPU 9 assignment checks. Refuse an already running
container or busy GPU. Monitor for foreign compute processes throughout runs.
Stop only the owned server process group and container, with `docker stop -t 60`
in cleanup. Never delete/create images, volumes, networks or containers.

All new raw artifacts reside under
`/lfs1/users/chyan/mini-sglang-engine-lab-runtime-6br2/prompt-6c/`.
Use atomic per-run writes, frozen implementation manifests, bounded diagnostics,
and resumable skip of VALID results. Retain failed attempts, do not overwrite.
Commit only code, tests, protocol, aggregate summaries and a report. Do not commit
prompts, token IDs, request-level raw data, runtime logs, or profiler traces.
