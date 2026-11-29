#!/usr/bin/env python3
"""Summarize matched graph, matched flat, and 24h multi-flow Lane-Max runs."""

import csv
import re
import statistics
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / "data/output_data/tsc/batch"
OUT = ROOT / "analysis/xuancheng_matched_graph_comparison"
OUT.mkdir(parents=True, exist_ok=True)

MODELS = {
    "matched_graph": ("Matched graph-DQN seed 0", "4/3 h20", "xmgc_matched_h20_mseed0"),
    "flat_h20": ("Flat lane-max DQN seed 0", "4/3 h20", "xgdm_single_h20"),
    "multiflow24h": ("Multi-flow lane-max DQN seed 0", "4/3 h00-h23", "xlm_matrix_multiflow24h_mseed0"),
}
FLOWS = {
    "0406h03": ("4/6 03:00", 981),
    "0407h10": ("4/7 10:00", 16890),
    "0404h07": ("4/4 07:00", 35059),
}
PATTERNS = {
    "matched_graph": re.compile(r"^xmgc_matched_h20_mseed0_(0406h03|0407h10|0404h07)_sseed([0-2])\.log$"),
    "flat_h20": re.compile(r"^xgdm_single_h20_(0406h03|0407h10|0404h07)_sseed([0-2])\.log$"),
    "multiflow24h": re.compile(r"^xlm_matrix_multiflow24h_mseed0_(0406h03|0407h10|0404h07)_sseed([0-2])\.log$"),
}
FINAL = re.compile(
    r"Final Travel Time is ([0-9.]+), mean rewards: (-?[0-9.]+), "
    r"queue: ([0-9.]+), delay: ([0-9.]+), throughput: ([0-9]+), "
    r"legacy_throughput: ([0-9]+), completion: ([0-9]+)/([0-9]+) \(([0-9.]+)%\)"
)


def parse(path, model, flow, seed):
    matches = FINAL.findall(path.read_text(errors="replace"))
    if not matches:
        return None
    travel, reward, queue, delay, throughput, legacy, completed, demand, completion = matches[-1]
    return {
        "model": model,
        "flow": flow,
        "simulator_seed": int(seed),
        "demand": int(demand),
        "travel_time_s": float(travel),
        "queue": float(queue),
        "delay": float(delay),
        "throughput": int(throughput),
        "legacy_throughput": int(legacy),
        "completed": int(completed),
        "completion_pct": float(completion),
        "mean_reward": float(reward),
        "source": str(path.relative_to(ROOT)),
    }


rows = []
for path in BATCH.glob("*.log"):
    for model, pattern in PATTERNS.items():
        match = pattern.match(path.name)
        if match:
            row = parse(path, model, *match.groups())
            if row:
                rows.append(row)
            break

seen = set()
for row in rows:
    key = (row["model"], row["flow"], row["simulator_seed"])
    if key in seen:
        raise ValueError(f"duplicate result: {key}")
    seen.add(key)
    if row["demand"] != FLOWS[row["flow"]][1]:
        raise ValueError(f"demand mismatch: {key}")
    if row["throughput"] != row["completed"]:
        raise ValueError(f"corrected throughput mismatch: {key}")

raw_fields = [
    "model", "flow", "simulator_seed", "demand", "travel_time_s", "queue",
    "delay", "throughput", "legacy_throughput", "completed", "completion_pct",
    "mean_reward", "source",
]
with (OUT / "raw_runs.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=raw_fields)
    writer.writeheader()
    writer.writerows(sorted(rows, key=lambda x: (
        list(FLOWS).index(x["flow"]), list(MODELS).index(x["model"]), x["simulator_seed"]
    )))

grouped = defaultdict(list)
for row in rows:
    grouped[(row["flow"], row["model"])].append(row)

metrics = ["travel_time_s", "queue", "delay", "throughput", "completion_pct", "mean_reward"]
summary = []
for flow, (flow_label, demand) in FLOWS.items():
    for model, (model_label, training_flow, _) in MODELS.items():
        group = grouped[(flow, model)]
        item = {
            "flow": flow,
            "flow_label": flow_label,
            "demand": demand,
            "model": model,
            "model_label": model_label,
            "training_flow": training_flow,
            "n": len(group),
        }
        for metric in metrics:
            values = [float(row[metric]) for row in group]
            item[f"{metric}_mean"] = statistics.mean(values) if values else ""
            item[f"{metric}_sd"] = statistics.stdev(values) if len(values) > 1 else (0.0 if values else "")
        summary.append(item)

with (OUT / "summary.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)


def value(item, metric, digits):
    if item[f"{metric}_mean"] == "":
        return "pending"
    return f"{item[f'{metric}_mean']:.{digits}f} ± {item[f'{metric}_sd']:.{digits}f}"


lines = [
    "# Xuancheng matched graph-DQN comparison",
    "",
    f"Completed runs: **{len(rows)}/27**. Each cell uses CityFlow simulator seeds 0, 1 and 2.",
    "",
    "| Test flow | Demand | Model | Training flow | N | Travel time (s) | Queue | Delay | Corrected throughput | Completion | Mean reward |",
    "|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
]
for item in summary:
    lines.append(
        f"| {item['flow_label']} | {item['demand']:,} | {item['model_label']} | {item['training_flow']} | {item['n']} | "
        f"{value(item, 'travel_time_s', 2)} | {value(item, 'queue', 4)} | {value(item, 'delay', 4)} | "
        f"{value(item, 'throughput', 1)} | {value(item, 'completion_pct', 2)}% | {value(item, 'mean_reward', 2)} |"
    )
lines += [
    "",
    "Matched graph and flat models were both trained on 4/3 h20 with model seed 42. Multi-flow was trained across 4/3 h00-h23. "
    "All reported throughput values are corrected completed-trip counts; `±` is sample SD across simulator seeds.",
]
(OUT / "README.md").write_text("\n".join(lines) + "\n")

with (OUT / "chart_data.tsv").open("w") as handle:
    handle.write("flow\tmodel\tcompletion_pct\ttravel_time_s\n")
    for item in summary:
        if item["n"]:
            handle.write(
                f"{item['flow_label']}\t{item['model_label']}\t"
                f"{item['completion_pct_mean']:.6f}\t{item['travel_time_s_mean']:.6f}\n"
            )

with (OUT / "chart_data_wide.tsv").open("w") as handle:
    handle.write("flow\tmatched_completion\tflat_completion\tmultiflow_completion\tmatched_travel\tflat_travel\tmultiflow_travel\n")
    indexed = {(item["flow"], item["model"]): item for item in summary}
    for flow, (label, _) in FLOWS.items():
        selected = [indexed[(flow, model)] for model in MODELS]
        if all(item["n"] for item in selected):
            handle.write(
                f"{label}\t"
                + "\t".join(f"{item['completion_pct_mean']:.6f}" for item in selected)
                + "\t"
                + "\t".join(f"{item['travel_time_s_mean']:.6f}" for item in selected)
                + "\n"
            )

print(f"summarized {len(rows)}/27 runs into {OUT}")
