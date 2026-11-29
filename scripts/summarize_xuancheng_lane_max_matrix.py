#!/usr/bin/env python3
import csv
import re
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / "data/output_data/tsc/batch"
OUT = ROOT / "analysis/xuancheng_lane_max_model_matrix"
OUT.mkdir(parents=True, exist_ok=True)

families = {
    "h00_single": "h00 Single-flow",
    "multiflow24h": "24h Multi-flow",
    "h07_new": "h07 Single-flow (new)",
    "h06_mid": "h06 Mid-demand Single-flow",
}
flows = {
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
name_pattern = re.compile(
    r"^xlm_matrix_(h00_single|multiflow24h|h07_new|h06_mid)_mseed([0-9]+)_"
    r"(0403h00|0406h03|0405h05|0407h10|0404h07)_sseed([0-9]+)\.log$"
)

rows = []
for path in sorted(BATCH.glob("xlm_matrix_*.log")):
    name_match = name_pattern.match(path.name)
    if not name_match:
        continue
    text = path.read_text(errors="replace")
    matches = pattern.findall(text)
    if not matches:
        continue
    family, model_seed, flow_id, simulator_seed = name_match.groups()
    travel, reward, queue, delay, throughput, legacy, completed, demand, completion = matches[-1]
    row = {
        "family": family,
        "model_seed": int(model_seed),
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
        "log": str(path.relative_to(ROOT)),
    }
    expected_demand = flows[flow_id][1]
    if row["demand"] != expected_demand:
        raise ValueError(f"Demand mismatch in {path}: {row['demand']} != {expected_demand}")
    if row["throughput"] != row["completed"]:
        raise ValueError(f"Throughput/completion mismatch in {path}")
    rows.append(row)

raw_fields = [
    "family", "model_seed", "flow", "simulator_seed", "demand",
    "travel_time_s", "queue", "delay", "throughput", "legacy_throughput",
    "completed", "completion_pct", "mean_reward", "log",
]
with (OUT / "raw_runs.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=raw_fields)
    writer.writeheader()
    writer.writerows(rows)

grouped = defaultdict(list)
for row in rows:
    grouped[(row["flow"], row["family"])].append(row)

metrics = ["travel_time_s", "queue", "delay", "throughput", "completion_pct", "mean_reward"]
summary_rows = []
for flow_id in flows:
    for family in families:
        group = grouped.get((flow_id, family), [])
        item = {
            "flow": flow_id,
            "flow_label": flows[flow_id][0],
            "demand": flows[flow_id][1],
            "family": family,
            "family_label": families[family],
            "n": len(group),
        }
        for metric in metrics:
            values = [float(row[metric]) for row in group]
            item[f"{metric}_mean"] = statistics.mean(values) if values else ""
            item[f"{metric}_sd"] = statistics.stdev(values) if len(values) > 1 else (0.0 if values else "")
        summary_rows.append(item)

summary_fields = list(summary_rows[0].keys())
with (OUT / "summary.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=summary_fields)
    writer.writeheader()
    writer.writerows(summary_rows)

expected = 60
lines = [
    "# Xuancheng Lane-Max DQN model/flow matrix",
    "",
    f"Completed runs: **{len(rows)}/{expected}**.",
    "",
    "Each model family uses its seed-0 checkpoint. Each cell aggregates simulator "
    "seeds 0, 1, and 2, so N=3 when complete.",
    "",
    "| Test flow | Demand | Model family | N | Travel time (s) | Queue | Delay | Throughput | Completion | Mean reward |",
    "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
]

def cell(item, metric, digits):
    if item[f"{metric}_mean"] == "":
        return "pending"
    return f"{item[f'{metric}_mean']:.{digits}f} +/- {item[f'{metric}_sd']:.{digits}f}"

for item in summary_rows:
    lines.append(
        f"| {item['flow_label']} | {item['demand']:,} | {item['family_label']} | {item['n']} | "
        f"{cell(item, 'travel_time_s', 2)} | {cell(item, 'queue', 4)} | "
        f"{cell(item, 'delay', 4)} | {cell(item, 'throughput', 1)} | "
        f"{cell(item, 'completion_pct', 2)}% | {cell(item, 'mean_reward', 2)} |"
    )

lines += [
    "",
    "`Throughput` is the corrected completed-trip count. Every accepted run is validated so that "
    "throughput equals the completion numerator and the completion denominator equals the flow demand.",
]
(OUT / "README.md").write_text("\n".join(lines) + "\n")
print(f"summarized {len(rows)}/{expected} runs into {OUT}")
