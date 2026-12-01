# Prompt 6C: GPU Timeline and Chunk-Size Ablation

## Decision

Completed on 2026-12-02 (Asia/Shanghai), starting from `21971e6`.
**15/15 planned diagnostic/DEV runs passed the harness validity gates: 480/480
requests, 16,704 delivered output tokens, exact requested lengths.**

Final CPU verification: **220 passed in 17.99 seconds**, no xfail; `compileall`
and `git diff --check` also passed. Profiler captures and raw runtime files are
not tracked by Git.

Neither candidate passed the preregistered short-request protection rule.
**No candidate was promoted, no default chunk size changed, and HOLDOUT was not
launched.** This is a completed screening experiment with a negative selection
result, not an interrupted HOLDOUT or evidence of a universal speedup.

Cross-configuration output-text hashes also differ. Length/protocol correctness
is established for these runs; semantic or bitwise model-output equivalence is
not. See the separate correctness limitation below.

- [Preregistered protocol](ENGINE_6C_PROTOCOL.md)
- [Sanitized aggregate data](../benchmark/examples/engine_6c_summary.json)
- Raw artifacts: `/lfs1/users/chyan/mini-sglang-engine-lab-runtime-6br2/prompt-6c/`
- Runtime fingerprint: `2ac445468a6b16cdb0999d48e831af8a368fece601c3d2d330142ce369c1fa39`

## Environment

| Item | Measured configuration |
| --- | --- |
| GPU | GPU 9, NVIDIA RTX A6000, 49,140 MiB |
| Driver | 535.146.02 |
| Container | Existing owned `llm-servelab-engine-6br2` |
| Image | `sha256:6e0b9f24bcf75cbe3ea72f22340eb9e85838220f3453a9044f419120e5ce79c6` |
| GPU runtime Python / PyTorch | 3.12.3 / 2.9.1+cu129 |
| CUDA runtime / Triton / FlashInfer | 12.9 / 3.5.1 / 0.5.3 |
| Installed SGLang package | 0.5.6.post2; these tests execute the Mini-SGLang fork |
| Model | Existing local Qwen3-8B, read-only mount, BF16, greedy sampling |
| CPU tests | `miles-dev`, Python 3.10.18 / PyTorch 2.5.1+cu121; no GPU initialization |
| Server parameters | Memory ratio .75; max running 64; CUDA graph max batch 32; FlashInfer; radix cache |
| Scheduling | v2 frozen parameters; step token budget 2048; only chunk cap varies in DEV |

The upstream-default comparator retains its own prefill budget behavior (up to
4096 from `max-extend-length`); it is a policy reference, not a chunk-only ablation.
The v2 512/1024/2048 comparison is the single-factor experiment.

## Correctness Repairs

1. **Overlap final-token loss:** the next forward advances `device_len` before
   the previous result is harvested. Completion formerly used that advanced
   device length. It now uses delivered host length, while device-side limits
   prevent another dispatch after output/context exhaustion. CPU tests cover
   1/2/4/16 tokens, overlap on/off, profiling on/off and context boundaries.
2. **Blocked continuation:** a new request unable to acquire resources could stop
   admission scanning before an already allocated chunked continuation. Scanning
   now permits those continuations without admitting later new requests out of
   order. CPU tests cover the one-table-slot/no-decode-progress case.
3. **Stronger acceptance:** client and scheduler counts must match AND every
   request must deliver its requested output length with `ignore_eos=True`.

The old Prompt 6A/6B measurements remain unchanged, but predate this completion
fix. Historical client/scheduler agreement did not prove exact output length.
Do not mix their throughput/TPOT/E2E values with this corrected measurement series
or describe the archived performance numbers as newly revalidated.

`min_prefill_budget_per_step` is currently ineffective in v2's budget calculation.
It was kept fixed; no result is attributed to it. First-admission starvation
counts do not measure continuation starvation or guarantee a TTFT bound.

## Experimental Control

Diagnostic seed: `20261211000`; DEV seed: `20261221000`. Each workload uses the
same exact prompt/arrival trace across variants, confirmed by trace fingerprints.
Each fresh server receives four warmup requests, excluded from measurements.
Recovery time is three seconds plus fresh model startup/warmup. No profiler is
enabled during DEV. Every result is atomically persisted and retains its source
fingerprint and full launch arguments.

| Phase / workload | Actual deterministic randomized order |
| --- | --- |
| Diagnostic / mixed | upstream, v2, v1 |
| Diagnostic / long-prefill | v1, upstream, v2 |
| DEV / mixed | 512, 2048, 1024 |
| DEV / long-prefill | 1024, 512, 2048 |
| DEV / starvation-stress | 512, 2048, 1024 |

These are short synthetic screening runs: mixed has 30 requests at 8 offered
RPS, long-prefill has 30 at 10 offered RPS, starvation-stress has 40 in a
2.88-second arrival cycle. There is one DEV repeat per condition. No confidence
interval, significance, steady-state capacity, or production-workload claim is
warranted. The conditional three-repeat HOLDOUT was deliberately not entered.

## GPU Evidence

Diagnostics record CUDA events around `engine.forward_batch`, host schedule and
observation timestamps, existing result-copy synchronization wait, and CPU/CUDA
Chrome traces. No extra per-step CUDA synchronization is introduced. Capture is
bounded at 256 forwards/scheduling attempts or the first idle point after work.

| Workload | Policy | Prefill steps | Decode steps | GPU forward p95 ms | CPU schedule p95 ms | Kernel-window busy % |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| mixed | upstream | 25 | 69 | 213.12 | 1.84 | 99.49 |
| mixed | v1 | 25 | 82 | 154.61 | 1.75 | 99.56 |
| mixed | v2 | 40 | 67 | 146.54 | 2.07 | 99.32 |
| long-prefill | upstream | 25 | 74 | 292.88 | 1.89 | 99.27 |
| long-prefill | v1 | 21 | 88 | 139.66 | 2.09 | 99.46 |
| long-prefill | v2 | 34 | 76 | 92.93 | 2.03 | 99.22 |

Kernel-window busy fraction is the union of CUDA kernel intervals across streams
on this one GPU, divided by the first-kernel-start to last-kernel-end window.
It is **not SM occupancy, whole-run utilization, or proof of optimal GPU kernels**.
Inter-kernel gap p99 is 5.70-7.49 microseconds within these captures; it includes
intra-layer gaps and is not a dedicated inter-batch-idle percentile.

GPU event spans include forward, sampling and output copy, not just kernels.
Host dispatch-to-observation spans include overlapped work and must not be added
as independent GPU durations. The traces do not support a claim that excessive
CPU launch gaps dominate the captured windows. They do establish different
prefill step counts and a measurable GPU scheduling tradeoff. The candidate chunk
variants were not separately kernel-profiled, so improved GEMM efficiency remains
a hypothesis, not a measured causal attribution.

## Unprofiled DEV Results

All latency values below are p95 milliseconds. Completed RPS uses last client
completion minus first send, including drain; it is not a hard-capacity estimate.

| Workload | Chunk | Overall TTFT | Short TTFT | TPOT | E2E | Completed RPS | Goodput RPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mixed | 512 | 675.96 | 376.73 | 120.24 | 4025.69 | 5.565 | 0.000 |
| mixed | 1024 | 551.06 | 395.57 | 112.17 | 3740.79 | 5.643 | 0.000 |
| mixed | 2048 | 403.72 | 403.72 | 105.84 | 3523.16 | 5.696 | 0.000 |
| long-prefill | 512 | 508.95 | 220.95 | 113.66 | 3640.25 | 6.865 | 0.000 |
| long-prefill | 1024 | 444.45 | 382.61 | 103.88 | 3543.06 | 6.900 | 0.000 |
| long-prefill | 2048 | 436.69 | 386.98 | 87.81 | 3464.18 | 6.921 | 0.000 |
| starvation-stress | 512 | 520.72 | 274.85 | 90.98 | 2322.36 | 10.919 | 1.638 |
| starvation-stress | 1024 | 443.53 | 359.54 | 87.96 | 2158.35 | 11.014 | 1.101 |
| starvation-stress | 2048 | 442.09 | 389.31 | 83.57 | 2054.48 | 11.100 | 1.943 |

![Single-repeat DEV results](assets/engine_6c_dev.png)

All nine runs have zero first-admission starvation events at the 400 ms threshold.
Client queue-delay p95 is 1.60-3.13 ms. There were no request failures, drain
failures, cancellations, policy failures, telemetry truncation, or leftover
waiting/running requests. VALID means the harness gates passed, **not that SLOs
were met**. Goodput uses TTFT <=200 ms, TPOT <=50 ms and E2E <=1200 ms jointly;
the mixed and long-prefill cells have zero goodput under that strict definition.

The 2048 mixed cell improves overall TTFT p95 by 40.3% and TPOT p95 by 12.0%
relative to 512, but its short-request TTFT is 7.2% worse. More importantly,
long-prefill short-request TTFT is 73.2% worse with 1024 and 75.1% worse with 2048.
Starvation-stress short-request TTFT is also worse (30.8% and 41.6%).

The mean per-workload TTFT p95 ratio is 0.8468 for 1024 and 0.7681 for 2048.
Both fail the preregistered <=10% short-request regression constraint.
`frozen_candidate.json` therefore records `selected: null`. The rule was not
relaxed after seeing results. A faster overall percentile is not enough to
justify a global setting when an important request class regresses this much.

## Output Equivalence Limitation

The following counts compare decoded output-text SHA-256 values on the same
request trace against v2/512. No raw prompt or generated token IDs are published.

| Phase / workload | Comparator | Equal output-text hashes / requests |
| --- | --- | ---: |
| Diagnostic / mixed | upstream, v1 | 17/30, 19/30 |
| Diagnostic / long-prefill | upstream, v1 | 24/30, 21/30 |
| DEV / mixed | 1024, 2048 | 18/30, 17/30 |
| DEV / long-prefill | 1024, 2048 | 20/30, 18/30 |
| DEV / starvation-stress | 1024, 2048 | 34/40, 35/40 |

The checks prove length/protocol agreement, not bitwise generation equivalence.
No first-divergence logit comparison or independent correctness baseline was
performed. Do not assume either floating-point sensitivity or KV corruption is
the cause. Both require targeted investigation before promoting a new policy or
claiming quality-preserving acceleration.

## Safety and Reproduction

Only the existing, ownership-verified project container was started/stopped.
Source/model mounts remained read-only. No other Docker object, image, volume or
network was modified; no image/model was downloaded or built, and no unrelated
GPU process was stopped. The controller checked foreign GPU processes throughout
model startup and measurement. Final state is `exited`; GPU 9 has no compute
processes and 4 MiB idle memory (the same baseline as before the experiment).

Two preflight attempts are retained separately: a client `PYTHONPATH` import
failure before any requests, and a 30-request client-valid smoke whose host
profile read failed because container-root output had mode 0600. The source-path
preflight and aggregate-export permissions were corrected. Neither attempt is
pooled into the 15-run matrix; no measured VALID matrix run was deleted.

```bash
cd /lfs1/users/chyan/mini-sglang-engine-lab
source /lfs1/users/chyan/miniconda3/bin/activate miles-dev
python -m pytest -q

# GPU commands recheck exact ownership, idleness and the frozen source manifest.
python -m benchmark.engine_6c_controller --phase diagnostic
python -m benchmark.engine_6c_controller --phase dev

# CPU-only regeneration after GPU cleanup.
python -m benchmark.engine_6c_results \
  --root /lfs1/users/chyan/mini-sglang-engine-lab-runtime-6br2/prompt-6c \
  --output benchmark/examples/engine_6c_summary.json
python -m benchmark.plot_engine_6c \
  --root /lfs1/users/chyan/mini-sglang-engine-lab-runtime-6br2/prompt-6c \
  --output docs/assets/engine_6c_dev.png
```

Completed points are skipped, not overwritten. Even a fully completed phase
currently starts/stops the verified container while checking its results; do not
invoke GPU commands merely to read the report. On source identity mismatch, stop
and create a distinct experiment series instead of overwriting a frozen run.

## Next Decision and Resume Claims

First establish a fixed-input, controlled-batching output reference and locate
the first differing logits/tokens, without publishing raw token sequences. Then
calibrate GPU prefill cost versus chunk size and decode contention, and test a
bounded adaptive chunk budget on fresh DEV seeds. Only a candidate that preserves
short-request latency and output correctness should enter repeated HOLDOUT.
Do not tune on the archived DEV results and then call the same traces HOLDOUT.

Defensible project claims now include identifying/fixing an overlapped-completion
bug, testing resource-pressure continuation progress, adding opt-in CUDA/kernel
timeline diagnostics, and executing a trace-paired 15-run GPU ablation with
explicit validity and safety gates. This screening experiment does **not** justify
a stable 40% latency improvement, general throughput/goodput improvement, GPU
kernel speedup, production SLO compliance, or bitwise generation-equivalence claim.
