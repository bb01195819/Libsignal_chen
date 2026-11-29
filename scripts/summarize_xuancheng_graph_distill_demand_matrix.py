#!/usr/bin/env python3
"""Summarize comparable Xuancheng Lane-Max, Graph and Distill evaluations."""

import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / "data/output_data/tsc/batch"
DISTILL = ROOT / "data/output_data/tsc/xuancheng_graph_distill_demand_matrix"
OUT = ROOT / "analysis/xuancheng_graph_distill_demand_matrix"
OUT.mkdir(parents=True, exist_ok=True)

families = {
    "graph_h20": ("Graph DQN Lane-Max-Reward (h20)", "4/3 h20", 12797),
    "equivariant_v3_h20": ("Equivariant v3 Graph DQN (h20)", "4/3 h20", 12797),
    "flat_comm_h20": ("Flat DQN + Neighbor Comm (h20)", "4/3 h20", 12797),
    "flat_comm_multiflow24h": ("Flat DQN + Neighbor Comm (24h)", "4/3 h00-h23", None),
    "streaming_distill_v1": ("Streaming Distill v1 (24 teachers)", "4/3 h00-h23", None),
    "streaming_distill_v2": ("Streaming Distill v2 (24 teachers)", "4/3 h00-h23", None),
    "multiflow24h": ("Lane-Max Multi-flow DQN (24h)", "4/3 h00-h23", None),
    "h00_single": ("Lane-Max Single-flow DQN (low)", "4/3 h00", 2694),
    "single_h20": ("Lane-Max Single-flow DQN (mid)", "4/3 h20", 12797),
    "h07_new": ("Lane-Max Single-flow DQN (high)", "4/3 h07", 35284),
}
flows = {
    "0403h00": ("4/3 00:00", 2694),
    "0406h03": ("4/6 03:00", 981),
    "0405h05": ("4/5 05:00", 2947),
    "0407h10": ("4/7 10:00", 16890),
    "0404h07": ("4/4 07:00 (unseen)", 35059),
}

final_pattern = re.compile(
    r"Final Travel Time is ([0-9.]+), mean rewards: (-?[0-9.]+), "
    r"queue: ([0-9.]+), delay: ([0-9.]+), throughput: ([0-9]+), "
    r"legacy_throughput: ([0-9]+), completion: ([0-9]+)/([0-9]+) \(([0-9.]+)%\)"
)
old_name = re.compile(
    r"^xlm_matrix_(h00_single|multiflow24h|h07_new)_mseed0_"
    r"(0403h00|0406h03|0405h05|0407h10|0404h07)_sseed([0-2])\.log$"
)
new_name = re.compile(
    r"^xgdm_(graph_h20|equivariant_v3_h20|flat_comm_h20|flat_comm_multiflow24h|single_h20)_"
    r"(0403h00|0406h03|0405h05|0407h10|0404h07)_sseed([0-2])\.log$"
)
distill_name = re.compile(
    r"^xgdm_(streaming_distill_v[12])_"
    r"(0403h00|0406h03|0405h05|0407h10|0404h07)_sseed([0-2])$"
)


def native_row(path, family, flow_id, simulator_seed):
    matches = final_pattern.findall(path.read_text(errors="replace"))
    if not matches:
        return None
    travel, reward, queue, delay, throughput, legacy, completed, demand, completion = matches[-1]
    return {
        "family": family,
        "flow": flow_id,
        "simulator_seed": int(simulator_seed),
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
for path in sorted(BATCH.glob("xlm_matrix_*.log")):
    match = old_name.match(path.name)
    if match:
        row = native_row(path, *match.groups())
        if row:
            rows.append(row)
for path in sorted(BATCH.glob("xgdm_*.log")):
    match = new_name.match(path.name)
    if match:
        row = native_row(path, *match.groups())
        if row:
            rows.append(row)
for path in sorted(DISTILL.glob("xgdm_streaming_distill_v[12]_*_sseed*")):
    match = distill_name.match(path.name)
    metrics_path = path / "metrics.json"
    if not match or not metrics_path.is_file():
        continue
    payload = json.loads(metrics_path.read_text())
    if not payload.get("complete") or payload.get("simulation_steps") != 3600:
        continue
    family, flow_id, simulator_seed = match.groups()
    rows.append({
        "family": family,
        "flow": flow_id,
        "simulator_seed": int(simulator_seed),
        "demand": int(payload["eligible_demand_vehicles"]),
        "travel_time_s": float(payload["average_travel_time_completed_vehicles_seconds"]),
        "queue": float(payload["queue"]),
        "delay": float(payload["delay"]),
        "throughput": int(payload["completed_vehicles"]),
        "legacy_throughput": "",
        "completed": int(payload["completed_vehicles"]),
        "completion_pct": float(payload["completion_rate"]) * 100.0,
        "mean_reward": float(payload["mean_reward"]),
        "source": str(metrics_path.relative_to(ROOT)),
    })

seen = set()
for row in rows:
    key = (row["family"], row["flow"], row["simulator_seed"])
    if key in seen:
        raise ValueError(f"duplicate result key: {key}")
    seen.add(key)
    expected_demand = flows[row["flow"]][1]
    if row["demand"] != expected_demand:
        raise ValueError(f"demand mismatch for {key}: {row['demand']} != {expected_demand}")
    if row["throughput"] != row["completed"]:
        raise ValueError(f"throughput/completion mismatch for {key}")

raw_fields = [
    "family", "flow", "simulator_seed", "demand", "travel_time_s", "queue",
    "delay", "throughput", "legacy_throughput", "completed", "completion_pct",
    "mean_reward", "source",
]
with (OUT / "raw_runs.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=raw_fields)
    writer.writeheader()
    writer.writerows(sorted(rows, key=lambda row: (
        list(flows).index(row["flow"]), list(families).index(row["family"]), row["simulator_seed"])))

grouped = defaultdict(list)
for row in rows:
    grouped[(row["flow"], row["family"])].append(row)

metrics = ["travel_time_s", "queue", "delay", "throughput", "completion_pct", "mean_reward"]
summary_rows = []
for flow_id in flows:
    for family in families:
        group = grouped.get((flow_id, family), [])
        label, training_flow, training_demand = families[family]
        item = {
            "flow": flow_id,
            "flow_label": flows[flow_id][0],
            "test_demand": flows[flow_id][1],
            "family": family,
            "family_label": label,
            "training_flow": training_flow,
            "training_demand": "multiple" if training_demand is None else training_demand,
            "n": len(group),
        }
        for metric in metrics:
            values = [float(row[metric]) for row in group]
            item[f"{metric}_mean"] = statistics.mean(values) if values else ""
            item[f"{metric}_sd"] = statistics.stdev(values) if len(values) > 1 else (0.0 if values else "")
        summary_rows.append(item)

with (OUT / "summary.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
    writer.writeheader()
    writer.writerows(summary_rows)


def cell(item, metric, digits):
    if item[f"{metric}_mean"] == "":
        return "pending"
    return f"{item[f'{metric}_mean']:.{digits}f} +/- {item[f'{metric}_sd']:.{digits}f}"


expected = len(families) * len(flows) * 3
lines = [
    "# Xuancheng Graph / Streaming Distill / demand-specific Lane-Max comparison",
    "",
    f"Completed runs: **{len(rows)}/{expected}**.",
    "",
    "Each family uses one completed checkpoint and every test cell uses simulator seeds 0, 1, and 2. "
    "The low/mid/high single-flow models were trained on 4/3 h00, h20 and h07 respectively.",
    "",
    "| Test flow | Demand | Model | Training flow | N | Travel time (s) | Queue | Delay | Throughput | Completion | Mean reward |",
    "|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
]
for item in summary_rows:
    lines.append(
        f"| {item['flow_label']} | {item['test_demand']:,} | {item['family_label']} | "
        f"{item['training_flow']} | {item['n']} | {cell(item, 'travel_time_s', 2)} | "
        f"{cell(item, 'queue', 4)} | {cell(item, 'delay', 4)} | "
        f"{cell(item, 'throughput', 1)} | {cell(item, 'completion_pct', 2)}% | "
        f"{cell(item, 'mean_reward', 2)} |"
    )
lines += [
    "",
    "`Throughput` is corrected completed-trip count. Queue, delay and mean reward for Streaming "
    "Distill v1/v2 are recomputed with the same decision-step aggregation and Lane-Max reward definition "
    "used by native LibSignal Lane-Max agents.",
]
(OUT / "README.md").write_text("\n".join(lines) + "\n")
print(f"summarized {len(rows)}/{expected} runs into {OUT}")
