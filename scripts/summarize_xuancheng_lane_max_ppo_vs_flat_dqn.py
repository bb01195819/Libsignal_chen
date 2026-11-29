#!/usr/bin/env python3
"""Summarize matched-flow Lane-Max PPO vs Flat Lane-Max DQN evaluations."""

import csv
import re
import statistics
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / "data/output_data/tsc/batch"
OUT = ROOT / "analysis/xuancheng_lane_max_ppo_vs_flat_dqn"
OUT.mkdir(parents=True, exist_ok=True)

flows = {
    "h20": ("4/3 20:00", 12797),
    "h07": ("4/3 07:00", 35284),
}
families = {
    "no_comm": "Flat Lane-Max DQN (no communication)",
    "neighbor_comm": "Flat Lane-Max DQN (+ neighbor communication)",
    "ppo_lane_max": "Lane-Max PPO",
}
final_re = re.compile(
    r"Final Travel Time is ([0-9.]+), mean rewards: (-?[0-9.]+), "
    r"queue: ([0-9.]+), delay: ([0-9.]+), throughput: ([0-9]+), "
    r"legacy_throughput: ([0-9]+), completion: ([0-9]+)/([0-9]+) \(([0-9.]+)%\)"
)


def parse(path, flow, family, seed):
    matches = final_re.findall(path.read_text(errors="replace"))
    if not matches:
        return None
    travel, reward, queue, delay, throughput, legacy, completed, demand, completion = matches[-1]
    return {
        "flow": flow,
        "family": family,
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

# Reuse the identical h20 DQN evaluations.
pair_re = re.compile(r"^xfc_pair_(no_comm_h20|neighbor_comm_h20)_0403h20_sseed([0-2])\.log$")
pair_family = {"no_comm_h20": "no_comm", "neighbor_comm_h20": "neighbor_comm"}
for path in BATCH.glob("xfc_pair_*.log"):
    match = pair_re.match(path.name)
    if match:
        old_family, seed = match.groups()
        row = parse(path, "h20", pair_family[old_family], seed)
        if row:
            rows.append(row)

# Reuse the identical h07 DQN evaluations from the earlier matched comparison.
h07_re = re.compile(r"^xpf_h07_(no_comm|neighbor_comm)_sseed([0-2])\.log$")
for path in BATCH.glob("xpf_h07_*.log"):
    match = h07_re.match(path.name)
    if match:
        family, seed = match.groups()
        row = parse(path, "h07", family, seed)
        if row:
            rows.append(row)

# Add the new true Lane-Max PPO evaluations.
ppo_re = re.compile(r"^xlmp_(h20|h07)_ppo_lane_max_sseed([0-2])\.log$")
for path in BATCH.glob("xlmp_*.log"):
    match = ppo_re.match(path.name)
    if match:
        flow, seed = match.groups()
        row = parse(path, flow, "ppo_lane_max", seed)
        if row:
            rows.append(row)

seen = set()
for row in rows:
    key = (row["flow"], row["family"], row["simulator_seed"])
    if key in seen:
        raise ValueError(f"duplicate result: {key}")
    seen.add(key)
    if row["demand"] != flows[row["flow"]][1]:
        raise ValueError(f"demand mismatch: {key}")
    if row["throughput"] != row["completed"]:
        raise ValueError(f"throughput mismatch: {key}")

fields = [
    "flow", "family", "simulator_seed", "demand", "travel_time_s", "queue",
    "delay", "throughput", "legacy_throughput", "completed", "completion_pct",
    "mean_reward", "source",
]
with (OUT / "raw_runs.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    writer.writerows(sorted(rows, key=lambda row: (
        list(flows).index(row["flow"]), list(families).index(row["family"]), row["simulator_seed"])))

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
    "# Xuancheng Lane-Max PPO vs Flat Lane-Max DQN",
    "",
    f"Completed runs: **{len(rows)}/18**.",
    "",
    "For each flow, all three models were trained on that same signal-legal-v2 flow. "
    "Training-seed-0 episode-200 checkpoints are evaluated with simulator seeds 0, 1, and 2.",
    "",
    "| Test/training flow | Demand | Model | N | Travel time (s) | Queue | Delay | Throughput | Completion | Mean reward |",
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
    "Throughput is the corrected completed-trip count. Completion is corrected throughput "
    "divided by eligible demand at the terminal simulation tick.",
    "",
    "All three models use the Lane-Max spillback reward family, but PPO and DQN have different "
    "optimization dynamics; traffic metrics remain the primary comparison.",
]
(OUT / "README.md").write_text("\n".join(lines) + "\n")
print(f"summarized {len(rows)}/18 runs into {OUT}")
