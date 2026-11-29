#!/usr/bin/env python3
"""Compare completed Graph Lane-Max DQN versions to the original flat DQN."""

import csv
import re
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / "data/output_data/tsc/batch"
SOURCE = ROOT / "analysis/xuancheng_graph_distill_demand_matrix/summary.csv"
OUT = ROOT / "analysis/xuancheng_graph_dqn_versions_comparison"
OUT.mkdir(parents=True, exist_ok=True)

flows = {
    "0403h00": ("4/3 00:00", 2694),
    "0406h03": ("4/6 03:00", 981),
    "0405h05": ("4/5 05:00", 2947),
    "0407h10": ("4/7 10:00", 16890),
    "0404h07": ("4/4 07:00 (unseen)", 35059),
}
families = {
    "single_h20": "Original flat Lane-Max DQN (h20)",
    "graph_h20": "Graph Lane-Max DQN (base)",
    "equivariant_v2": "Graph Lane-Max DQN (Equivariant v2)",
    "phase_equivariant": "Graph Lane-Max DQN (Phase-Equivariant)",
    "equivariant_v3_h20": "Graph Lane-Max DQN (Equivariant v3)",
}
source_families = {"single_h20", "graph_h20", "equivariant_v3_h20"}
metric_cols = {
    "travel_time_s": ("travel_time_s_mean", "travel_time_s_sd"),
    "queue": ("queue_mean", "queue_sd"),
    "delay": ("delay_mean", "delay_sd"),
    "throughput": ("throughput_mean", "throughput_sd"),
    "completion_pct": ("completion_pct_mean", "completion_pct_sd"),
    "mean_reward": ("mean_reward_mean", "mean_reward_sd"),
}
final_re = re.compile(
    r"Final Travel Time is ([0-9.]+), mean rewards: (-?[0-9.]+), queue: ([0-9.]+), "
    r"delay: ([0-9.]+), throughput: ([0-9]+), legacy_throughput: ([0-9]+), "
    r"completion: ([0-9]+)/([0-9]+) \(([0-9.]+)%\)"
)
new_re = re.compile(
    r"^xgdv_(equivariant_v2|phase_equivariant)_"
    r"(0403h00|0406h03|0405h05|0407h10|0404h07)_sseed([0-2])\.log$"
)

# Reuse the reviewed same-flow, same-simulator-seed results already in the
# 150-run matrix for the baseline, original Graph, and Equivariant v3.
summary = {}
with SOURCE.open() as handle:
    for item in csv.DictReader(handle):
        if item["family"] not in source_families:
            continue
        key = (item["flow"], item["family"])
        summary[key] = {
            "flow": item["flow"],
            "flow_label": item["flow_label"],
            "demand": int(item["test_demand"]),
            "family": item["family"],
            "family_label": families[item["family"]],
            "n": int(item["n"]),
            "training_flow": item["training_flow"],
            "training_checkpoint_seed": 0,
            "source": str(SOURCE.relative_to(ROOT)),
        }
        for metric, (mean_col, sd_col) in metric_cols.items():
            summary[key][f"{metric}_mean"] = float(item[mean_col])
            summary[key][f"{metric}_sd"] = float(item[sd_col])

# New runs cover the completed Equivariant v2 and Phase-Equivariant checkpoints.
new_rows = []
for path in BATCH.glob("xgdv_*.log"):
    match = new_re.match(path.name)
    if not match:
        continue
    family, flow, seed = match.groups()
    matches = final_re.findall(path.read_text(errors="replace"))
    if not matches:
        continue
    travel, reward, queue, delay, throughput, legacy, completed, demand, completion = matches[-1]
    if int(demand) != flows[flow][1] or int(throughput) != int(completed):
        raise ValueError(f"invalid demand/throughput in {path}")
    new_rows.append({
        "flow": flow,
        "flow_label": flows[flow][0],
        "demand": int(demand),
        "family": family,
        "family_label": families[family],
        "simulator_seed": int(seed),
        "travel_time_s": float(travel),
        "queue": float(queue),
        "delay": float(delay),
        "throughput": int(throughput),
        "legacy_throughput": int(legacy),
        "completion_pct": float(completion),
        "mean_reward": float(reward),
        "source": str(path.relative_to(ROOT)),
    })

seen = set()
for row in new_rows:
    key = (row["flow"], row["family"], row["simulator_seed"])
    if key in seen:
        raise ValueError(f"duplicate eval run: {key}")
    seen.add(key)

with (OUT / "new_runs.csv").open("w", newline="") as handle:
    fields = ["flow", "flow_label", "demand", "family", "family_label", "simulator_seed",
              "travel_time_s", "queue", "delay", "throughput", "legacy_throughput",
              "completion_pct", "mean_reward", "source"]
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    writer.writerows(sorted(new_rows, key=lambda r: (r["flow"], r["family"], r["simulator_seed"])))

grouped = defaultdict(list)
for row in new_rows:
    grouped[(row["flow"], row["family"])].append(row)
for (flow, family), group in grouped.items():
    result = {
        "flow": flow,
        "flow_label": flows[flow][0],
        "demand": flows[flow][1],
        "family": family,
        "family_label": families[family],
        "n": len(group),
        "training_flow": "4/3 h20",
        "training_checkpoint_seed": 0,
        "source": "xgdv evaluation logs",
    }
    for metric in metric_cols:
        values = [r[metric] for r in group]
        result[f"{metric}_mean"] = statistics.mean(values)
        result[f"{metric}_sd"] = statistics.stdev(values) if len(values) > 1 else 0.0
    summary[(flow, family)] = result

summary_rows = []
for flow in flows:
    for family in families:
        summary_rows.append(summary.get((flow, family), {
            "flow": flow,
            "flow_label": flows[flow][0],
            "demand": flows[flow][1],
            "family": family,
            "family_label": families[family],
            "n": 0,
            **{f"{m}_{stat}": "" for m in metric_cols for stat in ("mean", "sd")},
        }))

summary_fields = ["flow", "flow_label", "demand", "family", "family_label", "n",
                  "training_flow", "training_checkpoint_seed", "source"]
for metric in metric_cols:
    summary_fields.extend((f"{metric}_mean", f"{metric}_sd"))
with (OUT / "summary.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=summary_fields)
    writer.writeheader()
    for row in summary_rows:
        writer.writerow({field: row.get(field, "") for field in summary_fields})


def fmt(row, metric, digits=2):
    mean, sd = row.get(f"{metric}_mean", ""), row.get(f"{metric}_sd", "")
    if mean == "":
        return "pending"
    return f"{float(mean):.{digits}f} ± {float(sd):.{digits}f}"


by_key = {(row["flow"], row["family"]): row for row in summary_rows}
completed_cells = sum(row["n"] == 3 for row in summary_rows)
lines = [
    "# Graph Lane-Max DQN versions vs original flat Lane-Max DQN",
    "",
    f"Complete model-flow cells: **{completed_cells}/25**; evaluations: **{sum(int(row['n']) for row in summary_rows)}/75**.",
    "",
    "Each model uses its training-seed-0 episode-200 checkpoint. All models were trained on 4/3 h20 and evaluated on the same five signal-legal-v2 flows with simulator seeds 0, 1 and 2. Values are mean ± sample SD.",
    "",
    "| Test flow | Demand | Model | N | Travel time (s) ↓ | Queue ↓ | Delay ↓ | Throughput ↑ | Completion ↑ | Mean reward ↑ | Δ completion vs flat |",
    "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
]
for flow in flows:
    baseline = by_key[(flow, "single_h20")]
    for family in families:
        row = by_key[(flow, family)]
        if row["completion_pct_mean"] == "" or baseline["completion_pct_mean"] == "":
            delta = "pending"
        else:
            delta = f"{float(row['completion_pct_mean']) - float(baseline['completion_pct_mean']):+.2f} pp"
        lines.append(
            f"| {row['flow_label']} | {row['demand']:,} | {row['family_label']} | {row['n']} | "
            f"{fmt(row, 'travel_time_s')} | {fmt(row, 'queue', 4)} | {fmt(row, 'delay', 4)} | "
            f"{fmt(row, 'throughput', 1)} | {fmt(row, 'completion_pct')}% | "
            f"{fmt(row, 'mean_reward')} | {delta} |"
        )
lines += [
    "",
    "Throughput is the corrected completed-trip count. Completion is completed demand divided by eligible demand at the terminal simulation tick. `Mean reward` is reported for context; traffic outcome metrics are the primary comparison.",
]
(OUT / "README.md").write_text("\n".join(lines) + "\n")
print(f"summarized {sum(int(row['n']) for row in summary_rows)}/75 evaluations into {OUT}")
