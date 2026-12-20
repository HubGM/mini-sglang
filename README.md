# Mini-SGLang Engine Lab

**Deadline-aware continuous batching for mixed-length LLM requests.**

[Scheduler code][policy] · [GPU results](#gpu-results) · [Quick start](#quick-start) · [Changes from upstream][diff]

When a short request arrives during a long prefill, should the next GPU step
finish the prompt, start the new request, or decode another token? This fork
of [Mini-SGLang][upstream] makes that decision at each step using estimated
service time, request deadlines, and time already spent waiting.

On **Qwen3-8B / RTX A6000**, the new policy cut short-request p95 time to
first token (TTFT) from **349.3 to 221.7 ms** under long-prefill interference.
The trade-off was higher TTFT across all requests and **0.8% lower throughput**.

> **Where the code lives:** Use [`feature/deadline-token-scheduler`][branch]
> for the engine, tests, and benchmarks. Apart from this README, `main` retains
> the [upstream baseline][baseline]. The policy is opt-in.

## GPU results

Three workloads, three policies, and three paired repeats: **27 valid runs,
900 requests, and 29,520 of 29,520 requested output tokens delivered.**
Each run used a single RTX A6000 with Qwen3-8B in BF16, FlashInfer, and a
radix KV cache. Within each repeat, policies ran on the same GPU with the
same prompts and arrival times.

### Short requests vs. overall latency

The baseline is `upstream_default` **in the same corrected engine**. Each
cell compares medians of three runs. Throughput is completed requests per
second, not the rate of requests meeting a latency deadline.

| Workload | Short TTFT p95, default → v2 | Reduction | All TTFT p95, default → v2 | Throughput change |
|:--|--:|--:|--:|--:|
| Long-prefill interference | 349.3 → 221.7 ms | **36.5%** | 370.2 → 508.9 ms | −0.8% |
| Mixed lengths | 456.1 → 309.7 ms | **32.1%** | 485.4 → 706.5 ms | −2.9% |
| Starvation stress | 364.5 → 277.3 ms | **23.9%** | 372.4 → 518.4 ms | −1.9% |

Short-request p95 improved in **all nine paired comparisons**. Long prompts
spent more time between their first and last prefill chunks. This policy
prioritizes short requests at the expense of overall tail latency.

### Fairness vs. the first deadline scheduler

V1 could repeatedly defer a waiting request. V2 promotes requests that have
not received their first step after 250 ms. We count starvation separately:
a request must wait at least **400 ms** from enqueue to first scheduling.

| Workload | Max wait, v1 → v2 | Reduction | Starved requests, v1 → v2 |
|:--|--:|--:|--:|
| Mixed lengths | 603.1 → 151.4 ms | **74.9%** | 5 → 0 |
| Starvation stress | 393.6 → 95.4 ms | **75.8%** | 0 → 0 |
| Long-prefill interference | 161.5 → 83.7 ms | **48.2%** | 0 → 0 |

Wait is the median of the three per-run maxima. Counts are summed across
repeats. The default policy also recorded zero starvation events. First
scheduling does not guarantee first-token delivery within 400 ms.

<details>
<summary>Paired measurements and validation limits</summary>

These are replays of the [original workload definitions][traces] on
[`dba6c2d`][revision], after the final-token fix. They reuse the original
seeds, not a new holdout. Older measurements from before the fix are excluded.

| Short TTFT p95 (ms), default → v2 | Seed 20261101 | Seed 20261102 | Seed 20261103 |
|:--|--:|--:|--:|
| Long-prefill interference | 349.3 → 221.7 | 381.3 → 219.9 | 338.1 → 221.7 |
| Mixed lengths | 567.5 → 403.4 | 456.1 → 300.8 | 402.2 → 309.7 |
| Starvation stress | 362.0 → 275.9 | 364.5 → 277.3 | 368.3 → 296.8 |

The replay checked every requested output length with `ignore_eos` enabled,
in addition to the [scheduler validation checks][checks]. All eight fixed
greedy inputs produced identical token sequences across policies in a
separate control. Under concurrent replay, only **218/300** paired v2 and
default responses had identical text hashes. The cause is unresolved;
the measurements establish length and protocol correctness, not output
equivalence.

</details>

## How the scheduler works

Upstream provides the model runtime, chunked prefill, radix cache, and CUDA
execution. This fork changes **which requests run next**, how the engine
handles cancellation, and how it verifies completed work.

```mermaid
flowchart LR
    W["Waiting prompts"] --> S["Request and KV snapshot"]
    R["Running decodes"] --> S
    S --> P["Deadline policy"]
    P --> V["Validate decision"]
    V -->|"Valid"| G["Run one GPU step"]
    V -->|"Invalid"| F["Roll back and use default"]
    F --> G
    G -.->|"Measured step time"| P
```

- **[Step selection][budget].** Each step runs either prefill or decode.
  The tested configuration caps a step at 2,048 tokens and each prompt chunk
  at 512. An urgent new request can go before the next chunk of a long prompt.
- **[Deadline scoring][policy].** Before the first token, the scheduler subtracts
  request age and estimated remaining prefill time from the TTFT target.
  Afterward, it uses the smaller of the end-to-end and next-token time budgets.
  Moving averages of completed steps update both cost estimates.
- **[Progress under contention][design].** Queue sizes and deadline slack
  set a target of 20–60% decode steps. With both phases runnable, v2 limits
  consecutive prefill steps to two and decode-only steps to one. Unserved
  requests become urgent at 100 ms and enter the highest-priority FIFO at 250 ms.

## Runtime correctness

**Overlapped completion.** While the host was collecting one result, the
next GPU forward could already have advanced the device sequence length.
Using that length to decide completion could drop the final token. The
[completion check][completion] now counts tokens delivered to the host,
while the device length still limits dispatch. [Regression tests][overlap]
cover overlap on/off and context boundaries.

**Cancellation and KV ownership.** A disconnect or explicit cancel removes
the request from future batches. If a GPU step is in flight, cleanup waits
for its completion before releasing request-owned pages and unlocking the
shared prefix. A [separate 200-request stress test][cancel] covered planned
cancellation rates from 0% to 50%, with zero failed or orphaned requests.

**Chunk-size ablation.** A separate [15-run GPU study][profile]
tested larger chunks. Neither 1,024 nor 2,048 tokens met the short-request
latency criterion, so the tested configuration kept the 512-token cap.

## Quick start

Clone the implementation branch. Use a Linux environment with Python 3.12
and a compatible PyTorch/CUDA toolchain for GPU serving. The scheduler and
engine tests do not require a running model.

```bash
git clone --branch feature/deadline-token-scheduler https://github.com/HubGM/mini-sglang.git
cd mini-sglang
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
CUDA_VISIBLE_DEVICES="" python -m pytest -q
```

<details>
<summary>Run the v2 policy on one GPU with local Qwen3-8B weights</summary>

Use an allocated GPU and a local directory containing the model and tokenizer.
The example mirrors the v2 scheduling parameters above. The server listens
on loopback port 1919 and uses port 1920 for distributed initialization.

```bash
export MODEL_DIR=/path/to/Qwen3-8B
python -m minisgl \
  --model-path "$MODEL_DIR" --dtype bfloat16 --host 127.0.0.1 --port 1919 \
  --attention-backend fi --cache-type radix --memory-ratio 0.75 \
  --max-running-requests 64 --cuda-graph-max-bs 32 --max-extend-length 4096 \
  --scheduling-policy deadline_aging_v2 \
  --max-step-tokens 2048 --max-prefill-chunk-tokens 512 \
  --max-consecutive-prefill-steps 2 --max-decode-only-steps 1 \
  --min-prefill-budget-per-step 512 --prefill-urgent-threshold-ms 100 \
  --hard-max-wait-ms 250 --starvation-threshold-ms 400 \
  --min-decode-reserve-ratio 0.20 --max-decode-reserve-ratio 0.60 \
  --scheduler-request-sample-rate 1 --scheduler-max-step-records 10000
```

From another terminal, check readiness and send a streaming request:

```bash
curl -fsS http://127.0.0.1:1919/health
curl -N http://127.0.0.1:1919/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3-8B","messages":[{"role":"user","content":"Explain chunked prefill."}],"max_tokens":64,"stream":true}'
```

For a baseline, restart with `--scheduling-policy upstream_default`.
A single request checks the API, not the latency results. See the
[trace generator][traces] and [experiment matrix][matrix] for workload
shapes, policy ordering, and repeat seeds.

</details>

## Related work

- [LLM-ServeLab][serving] chooses **which replica** receives a request.
  This fork schedules work **inside one replica**.
- [Upstream Mini-SGLang][upstream] provides the original inference engine.
  See the [original README][original] for upstream benchmarks and the
  [MIT license][license] for attribution.

[branch]: https://github.com/HubGM/mini-sglang/tree/feature/deadline-token-scheduler
[policy]: https://github.com/HubGM/mini-sglang/blob/dba6c2ddc20bef0e0462cc236184188e19d40f1b/python/minisgl/scheduler/advanced_policy.py#L410
[diff]: https://github.com/HubGM/mini-sglang/compare/144024ee9cb96adf5fb6efba8898e6a61b42ad9f...dba6c2ddc20bef0e0462cc236184188e19d40f1b
[upstream]: https://github.com/sgl-project/mini-sglang
[baseline]: https://github.com/sgl-project/mini-sglang/tree/144024ee9cb96adf5fb6efba8898e6a61b42ad9f
[traces]: https://github.com/HubGM/mini-sglang/blob/dba6c2ddc20bef0e0462cc236184188e19d40f1b/benchmark/deadline_experiment.py#L115
[revision]: https://github.com/HubGM/mini-sglang/tree/dba6c2ddc20bef0e0462cc236184188e19d40f1b
[checks]: https://github.com/HubGM/mini-sglang/blob/dba6c2ddc20bef0e0462cc236184188e19d40f1b/benchmark/deadline_v2_matrix.py#L322
[budget]: https://github.com/HubGM/mini-sglang/blob/dba6c2ddc20bef0e0462cc236184188e19d40f1b/python/minisgl/scheduler/advanced_policy.py#L55
[design]: https://github.com/HubGM/mini-sglang/blob/dba6c2ddc20bef0e0462cc236184188e19d40f1b/docs/DUAL_SLO_SCHEDULER.md
[completion]: https://github.com/HubGM/mini-sglang/blob/dba6c2ddc20bef0e0462cc236184188e19d40f1b/python/minisgl/scheduler/scheduler.py#L260
[overlap]: https://github.com/HubGM/mini-sglang/blob/dba6c2ddc20bef0e0462cc236184188e19d40f1b/tests/scheduler/test_overlap_completion.py
[cancel]: https://github.com/HubGM/mini-sglang/blob/dba6c2ddc20bef0e0462cc236184188e19d40f1b/docs/CANCELLATION_AND_FAILURE_RECOVERY.md
[profile]: https://github.com/HubGM/mini-sglang/blob/dba6c2ddc20bef0e0462cc236184188e19d40f1b/docs/ENGINE_6C_REPORT.md
[matrix]: https://github.com/HubGM/mini-sglang/blob/dba6c2ddc20bef0e0462cc236184188e19d40f1b/benchmark/deadline_v2_matrix.py#L193
[serving]: https://github.com/HubGM/LLM-ServeLab
[original]: https://github.com/sgl-project/mini-sglang/blob/144024ee9cb96adf5fb6efba8898e6a61b42ad9f/README.md
[license]: https://github.com/HubGM/mini-sglang/blob/dba6c2ddc20bef0e0462cc236184188e19d40f1b/LICENSE
