"""Plot a complete, trace-paired nine-run DEV grid; never launch a workload."""

import argparse
import json
import math
from pathlib import Path

WORKLOADS = ("mixed", "long-prefill-interference", "starvation-stress")
VARIANTS = (("v2", 512), ("chunk1024", 1024), ("chunk2048", 2048))
PANELS = (("Overall TTFT p95", "Latency (ms)"), ("Short-request TTFT p95", "Latency (ms)"),
          ("TPOT p95", "Latency (ms)"), ("Completed RPS", "Requests/s"))


def load_dev(root: Path) -> dict:
    directory, rows = root / "results/dev", {}
    if len(list(directory.glob("*.summary.json"))) != 9:
        raise ValueError("Require exactly nine DEV summaries in ROOT/results/dev")
    for workload in WORKLOADS:
        fingerprints = set()
        for variant, chunk in VARIANTS:
            run_id = f"dev-{workload}-{variant}-r1"
            record = json.loads((directory / f"{run_id}.summary.json").read_text())
            if (record.get("formal_valid") is not True or record.get("profiled") is not False
                    or record.get("repeat") != 1 or record.get("cycles") != 1
                    or record.get("variant") != variant or record.get("workload") != workload
                    or record.get("run_id") != run_id or record.get("config", {}).get("chunk") != chunk
                    or record.get("policy") != "deadline_aging_v2"):
                raise ValueError(f"{run_id}: require VALID, unprofiled, single-repeat DEV identity")
            fingerprint = record.get("trace_fingerprint")
            if not isinstance(fingerprint, str) or not fingerprint:
                raise ValueError(f"{run_id}: missing trace fingerprint")
            fingerprints.add(fingerprint)
            values = (record["ttft_ms"]["p95"], record["per_class"]["short"]["ttft_ms"]["p95"],
                      record["tpot_ms"]["p95"], record["completed_rps"])
            if any(isinstance(v, bool) or not isinstance(v, (int, float))
                   or not math.isfinite(v) or v < 0 for v in values):
                raise ValueError(f"{run_id}: missing or invalid metric; no points may be omitted")
            rows[workload, chunk] = values
        if len(fingerprints) != 1:
            raise ValueError(f"{workload}: DEV variants are not trace-paired")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Prompt6C root containing results/dev")
    parser.add_argument("--output", type=Path, required=True, help="Output PNG path")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png":
        parser.error("--output must be a PNG path")
    try:
        rows = load_dev(args.root)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.error(str(exc))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for panel, ax in enumerate(axes.flat):
        for j, (workload, color) in enumerate(zip(WORKLOADS, ("#2563eb", "#0f766e", "#c2415b"))):
            ax.bar([i + (j - 1) * .24 for i in range(3)],
                   [rows[workload, chunk][panel] for _, chunk in VARIANTS],
                   width=.24, color=color, label=workload.replace("-", " "))
        ax.set(title=PANELS[panel][0], ylabel=PANELS[panel][1], xlabel="Prefill chunk cap (tokens)")
        ax.set_xticks(range(3), [str(chunk) for _, chunk in VARIANTS])
        ax.set_ylim(bottom=0)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("Prompt6C: Single-repeat DEV / No profiler", fontsize=16)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.5, .94), ncol=3, frameon=False)
    fig.subplots_adjust(top=.82, hspace=.42, wspace=.25)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, format="png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
