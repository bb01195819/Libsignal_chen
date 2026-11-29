#!/usr/bin/env python3
"""Summarize matched-flow PPO vs Flat Lane-Max DQN comparisons."""

import csv
import re
import statistics
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / "data/output_data/tsc/batch"
OUT = ROOT / "analysis/xuancheng_ppo_vs_flat_dqn_h20_h07"
OUT.mkdir(parents=True, exist_ok=True)

flows = {
    "h20": ("4/3 20:00", 12797),
    "h07": ("4/3 07:00", 35284),
}
families = {
    "no_comm": "Flat Lane-Max DQN (no communication)",
    "neighbor_comm": "Flat Lane-Max DQN (+ neighbor communication)",
    "ppo": "PPO",
}

final_re = re.compile(
    r"Final Travel Time is ([0-9.]+), mean rewards: (-?[0-9.]+), "
    r"queue: ([0-9.]+), delay: ([0-9.]+), throughput: ([0-9]+), "
    r"legacy_throughput: ([0-9]+), completion: ([0-9]+)/([0-9]+) \(([0-9.]+)%\)"
)
file_re = re.compile(r"^xpf_(h20|h07)_(no_comm|neighbor_comm|ppo)_sseed([0-2])\.log$")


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
for path in BATCH.glob("xpf_*.log"):
    match = file_re.match(path.name)
    if match:
        row = parse(path, *match.groups())
        if row:
            rows.append(row)

# Reuse the already completed, identical h20 DQN evaluations.
reuse = {
    "no_comm": "no_comm_h20",
    "neighbor_comm": "neighbor_comm_h20",
}
pair_re = re.compile(r"^xfc_pair_(no_comm_h20|neighbor_comm_h20)_0403h20_sseed([0-2])\.log$")
for path in BATCH.glob("xfc_pair_*.log"):
    match = pair_re.match(path.name)
    if match:
        old_family, seed = match.groups()
        family = next(key for key, value in reuse.items() if value == old_family)
        row = parse(path, "h20", family, seed)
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
    "# Xuancheng PPO vs Flat Lane-Max DQN on matched h20 and h07 flows",
    "",
    f"Completed runs: **{len(rows)}/18**.",
    "",
    "For each flow, all three models were trained on that same flow. The training-seed-0 "
    "episode-200 checkpoint is evaluated with simulator seeds 0, 1, and 2.",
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
    "Mean reward is environment-dependent policy reward and is shown for diagnostics; the "
    "traffic metrics are the primary cross-algorithm comparison because PPO and Lane-Max DQN "
    "optimize different reward definitions.",
]
(OUT / "README.md").write_text("\n".join(lines) + "\n")
print(f"summarized {len(rows)}/18 runs into {OUT}")
