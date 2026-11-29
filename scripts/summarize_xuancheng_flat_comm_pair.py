#!/usr/bin/env python3
"""Summarize paired h20 Flat Lane-Max DQN communication evaluations."""

import csv
import re
import statistics
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / "data/output_data/tsc/batch"
OUT = ROOT / "analysis/xuancheng_flat_comm_pair"
OUT.mkdir(parents=True, exist_ok=True)

families = {
    "no_comm_h20": "Flat Lane-Max DQN h20 (no communication)",
    "neighbor_comm_h20": "Flat Lane-Max DQN h20 (+ neighbor communication)",
}
flows = {
    "0403h20": ("4/3 20:00 (training flow)", 12797),
    "0403h00": ("4/3 00:00", 2694),
    "0406h03": ("4/6 03:00", 981),
    "0405h05": ("4/5 05:00", 2947),
    "0407h10": ("4/7 10:00", 16890),
    "0404h07": ("4/4 07:00 (unseen)", 35059),
}

pattern = re.compile(
    r"Final Travel Time is ([0-9.]+), mean rewards: (-?[0-9.]+), "
    r"queue: ([0-9.]+), delay: ([0-9.]+), throughput: ([0-9]+), "
    r"legacy_throughput: ([0-9]+), completion: ([0-9]+)/([0-9]+) \(([0-9.]+)%\)"
)
old_names = {
    "single_h20": "no_comm_h20",
    "flat_comm_h20": "neighbor_comm_h20",
}
old_re = re.compile(
    r"^xgdm_(single_h20|flat_comm_h20)_"
    r"(0403h00|0406h03|0405h05|0407h10|0404h07)_sseed([0-2])\.log$"
)
new_re = re.compile(
    r"^xfc_pair_(no_comm_h20|neighbor_comm_h20)_0403h20_sseed([0-2])\.log$"
)


def parse(path, family, flow, seed):
    matches = pattern.findall(path.read_text(errors="replace"))
    if not matches:
        return None
    travel, reward, queue, delay, throughput, legacy, completed, demand, completion = matches[-1]
    return {
        "family": family,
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
for path in BATCH.glob("xgdm_*.log"):
    match = old_re.match(path.name)
    if match:
        old_family, flow, seed = match.groups()
        row = parse(path, old_names[old_family], flow, seed)
        if row:
            rows.append(row)
for path in BATCH.glob("xfc_pair_*.log"):
    match = new_re.match(path.name)
    if match:
        family, seed = match.groups()
        row = parse(path, family, "0403h20", seed)
        if row:
            rows.append(row)

seen = set()
for row in rows:
    key = (row["family"], row["flow"], row["simulator_seed"])
    if key in seen:
        raise ValueError(f"duplicate result: {key}")
    seen.add(key)
    if row["demand"] != flows[row["flow"]][1]:
        raise ValueError(f"demand mismatch: {key}")
    if row["throughput"] != row["completed"]:
        raise ValueError(f"throughput mismatch: {key}")

raw_fields = list(rows[0]) if rows else [
    "family", "flow", "simulator_seed", "demand", "travel_time_s", "queue",
    "delay", "throughput", "legacy_throughput", "completed", "completion_pct",
    "mean_reward", "source",
]
with (OUT / "raw_runs.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=raw_fields)
    writer.writeheader()
    writer.writerows(sorted(rows, key=lambda r: (
        list(flows).index(r["flow"]), list(families).index(r["family"]), r["simulator_seed"])))

grouped = defaultdict(list)
for row in rows:
    grouped[(row["flow"], row["family"])].append(row)
metrics = ["travel_time_s", "queue", "delay", "throughput", "completion_pct", "mean_reward"]
summary = []
for flow in flows:
    for family in families:
        group = grouped[(flow, family)]
        item = {
            "flow": flow,
            "flow_label": flows[flow][0],
            "demand": flows[flow][1],
            "family": family,
            "family_label": families[family],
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


def cell(item, metric, digits):
    if item[f"{metric}_mean"] == "":
        return "pending"
    return f"{item[f'{metric}_mean']:.{digits}f} +/- {item[f'{metric}_sd']:.{digits}f}"


lines = [
    "# Xuancheng h20 Flat Lane-Max DQN: no communication vs neighbor communication",
    "",
    f"Completed runs: **{len(rows)}/36**.",
    "",
    "Both models were trained on the same 4/3 h20 signal-legal flow. Each cell uses "
    "the seed-0 checkpoint evaluated with simulator seeds 0, 1, and 2.",
    "",
    "| Test flow | Demand | Model | N | Travel time (s) | Queue | Delay | Throughput | Completion | Mean reward |",
    "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
]
for item in summary:
    lines.append(
        f"| {item['flow_label']} | {item['demand']:,} | {item['family_label']} | {item['n']} | "
        f"{cell(item, 'travel_time_s', 2)} | {cell(item, 'queue', 4)} | "
        f"{cell(item, 'delay', 4)} | {cell(item, 'throughput', 1)} | "
        f"{cell(item, 'completion_pct', 2)}% | {cell(item, 'mean_reward', 2)} |"
    )
lines += [
    "",
    "Throughput is the corrected completed-trip count. Completion is completed vehicles "
    "divided by eligible demand at the terminal simulation tick.",
]
(OUT / "README.md").write_text("\n".join(lines) + "\n")
print(f"summarized {len(rows)}/36 runs into {OUT}")
