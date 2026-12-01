from __future__ import annotations

import argparse
import asyncio
import random
from dataclasses import replace

import pytest

from benchmark import engine_profile_experiment as experiment


class Tokenizer:
    vocab_size = 64

    def decode(self, ids):
        return "".join(chr(65 + token) for token in ids)

    def encode(self, text, add_special_tokens=False):
        return [ord(char) - 65 for char in text]


def arguments(**changes):
    values = dict(
        workload="mixed", policy="arbitrary-label", run_id="cpu-run", seed=17,
        cycles=1, model="/models/local", tokenizer="/models/local", base_url="http://test",
        timeout=600.0, drain_timeout=60.0, no_warmup=False, profiled=False,
    )
    values.update(changes)
    return argparse.Namespace(**values)


def workload():
    return [
        experiment.WorkItem(
            request_hash=f"request-{index}", request_class="short", request_role="decode",
            input_len=64, output_len=4, scheduled_offset_s=index * 0.125,
            prompt=f"private prompt {index}",
        )
        for index in range(30)
    ]


def metric(item):
    sent = item.scheduled_offset_s
    return experiment.RequestMetric(
        request_hash=item.request_hash, request_class=item.request_class,
        request_role=item.request_role, input_len=item.input_len,
        expected_output_tokens=item.output_len, output_tokens=item.output_len,
        sse_chunks=item.output_len, scheduled_offset_s=sent, send_offset_s=sent,
        first_token_offset_s=sent + 0.01, end_offset_s=sent + 0.04,
        queue_delay_ms=0.0, ttft_ms=10.0, tpot_ms=10.0, e2e_ms=40.0,
        output_hash="output-hash", status_code=200, terminal_reason="stop",
        error_code=None, slo_good=True,
    )


def summary(items, metrics, **changes):
    health = dict(ready=True, waiting_count=0, running_count=0, failed_count=0,
                  cancelled_count=0, fatal_error=None)
    return experiment.build_summary(arguments(**changes), items, metrics, health, health, {})


@pytest.mark.parametrize("name,count,period", [
    ("mixed", 30, 3.75),
    ("long-prefill-interference", 30, 3.0),
    ("starvation-stress", 40, 2.88),
])
def test_cycles_preserve_schedule_and_exact_prompt_trace(name, count, period):
    tokenizer = Tokenizer()
    state = random.getstate()
    first = experiment.build_expanded_workload(tokenizer, name, 17, 3)
    second = experiment.build_expanded_workload(tokenizer, name, 17, 3)
    assert random.getstate() == state
    assert first == second
    assert experiment.trace_fingerprint(first) == experiment.trace_fingerprint(second)
    assert len(first) == count * 3
    assert len({item.request_hash for item in first}) == len(first)
    for cycle in range(3):
        base = experiment.build_workload(tokenizer, name, 17 + cycle)
        expanded = first[cycle * count:(cycle + 1) * count]
        assert [item.prompt for item in expanded] == [item.prompt for item in base]
        assert [item.scheduled_offset_s for item in expanded] == pytest.approx(
            [item.scheduled_offset_s + cycle * period for item in base]
        )
    assert first[count].prompt != first[0].prompt
    changed = [replace(first[0], prompt="changed"), *first[1:]]
    assert experiment.trace_fingerprint(changed) != experiment.trace_fingerprint(first)


def test_complete_results_keep_controller_schema_and_policy_independent_trace():
    items = workload()
    metrics = [metric(item) for item in items]
    result = summary(items, metrics)
    other_policy = summary(items, metrics, policy="another-policy")
    assert result["client_valid"] is result["valid"] is True
    assert result["trace_hash"] == result["trace_fingerprint"] == other_policy["trace_hash"]
    assert result["per_class"]["short"]["ttft_ms"]["p95"] == 10.0
    assert result["expected_requests"] == result["actual_requests"] == 30
    assert result["measurement_denominator_s"] == pytest.approx(29 * 0.125 + 0.04)
    assert result["output_count_discrepancies"]["exact_count_required"] is True
    assert result["timeout_s"] == 600
    assert not summary(items, metrics, profiled=True)["formal_performance_eligible"]


def test_three_of_four_output_tokens_is_invalid_and_raw_counts_are_retained():
    items = workload()
    metrics = [metric(item) for item in items]
    metrics[0] = replace(metrics[0], output_tokens=3, sse_chunks=3)
    result = summary(items, metrics)
    assert not result["client_valid"]
    assert not result["valid"]
    assert "output_count_mismatch" in result["invalid_reasons"]
    assert result["expected_output_tokens"] == 120
    assert result["actual_output_tokens"] == 119
    assert result["result_arrays"]["output_tokens"][0] == 3
    assert result["result_arrays"]["expected_output_tokens"][0] == 4
    assert result["output_count_discrepancies"]["observed_minus_expected_total"] == -1


@pytest.mark.parametrize("case", ["empty", "truncated", "zero", "http_error", "unterminated"])
def test_incomplete_or_failed_results_fail_closed(case):
    items = workload()
    metrics = [metric(item) for item in items]
    if case == "empty":
        metrics = []
    elif case == "truncated":
        metrics.pop()
    elif case == "zero":
        metrics[0] = replace(metrics[0], output_tokens=0, sse_chunks=0)
    elif case == "http_error":
        metrics[0] = replace(metrics[0], status_code=500, error_code="HTTPStatusError")
    else:
        metrics[0] = replace(metrics[0], terminal_reason=None)
    result = summary(items, metrics)
    assert not result["client_valid"]
    assert result["invalid_reasons"]


def test_measurement_timeout_cancels_pending_requests_and_keeps_completed(monkeypatch):
    items = workload()[:2]
    cancelled = []

    async def fake_run_one(client, *, item, **kwargs):
        if item == items[0]:
            return metric(item)
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.append(item.request_hash)

    monkeypatch.setattr(experiment, "run_one", fake_run_one)
    records, error = asyncio.run(experiment.collect_results(
        None, base_url="http://test", model="/models/local", items=items,
        origin=0, timeout_s=0.02,
    ))
    assert records == [metric(items[0])]
    assert error == "measurement_timeout"
    assert cancelled == [items[1].request_hash]
