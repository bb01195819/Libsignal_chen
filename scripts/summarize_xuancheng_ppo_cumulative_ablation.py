#!/usr/bin/env python3
"""Summarize the final metrics of the cumulative PPO ablation runs."""

from __future__ import annotations

import csv
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / "data/output_data/tsc/batch"
OUTPUT = ROOT / "analysis/xuancheng_ppo_cumulative_ablation"
STAGES = (
    ("s1_lane_max", "1: lane-max reward"),
    ("s2_normalized", "1+2: lane-max + capacity normalization"),
    ("s3_relu", "1+2+3: lane-max + normalization + ReLU"),
    ("s4_tuned", "1+2+3+4: previous + tuned PPO"),
)
FINAL_RE = re.compile(
    r"Final Travel Time is (?P<travel>[-+0-9.eE]+), mean rewards: "
    r"(?P<reward>[-+0-9.eE]+), queue: (?P<queue>[-+0-9.eE]+), "
    r"delay: (?P<delay>[-+0-9.eE]+), throughput: (?P<throughput>\d+), "
    r"legacy_throughput: (?P<legacy>\d+), completion: "
    r"(?P<completed>\d+)/(?P<demand>\d+) \((?P<completion>[-+0-9.eE]+)%\)"
)


def main() -> None:
    rows = []
    for stage, description in STAGES:
        for hour in ("07", "20"):
            label = f"xuancheng_ppo_ablation_{stage}_h{hour}_seed0_200"
            log = BATCH / f"{label}.log"
            matches = list(FINAL_RE.finditer(log.read_text(errors="replace")))
            if not matches:
                raise RuntimeError(f"No final metrics in {log}")
            values = matches[-1].groupdict()
            rows.append({
                "stage": stage,
                "description": description,
                "flow": f"h{hour}",
                "model_seed": 42,
                "simulator_seed": 0,
                "travel_time_s": float(values["travel"]),
                "queue": float(values["queue"]),
                "delay": float(values["delay"]),
                "throughput": int(values["throughput"]),
                "completion_pct": float(values["completion"]),
                "mean_reward": float(values["reward"]),
                "completed": int(values["completed"]),
                "demand": int(values["demand"]),
                "source_log": str(log.relative_to(ROOT)),
            })

    OUTPUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT / "results.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    readme = [
        "# Xuancheng cumulative PPO ablation results",
        "",
        "All runs use one training seed (model seed 42, simulator seed 0), 200 episodes,",
        "and the same signal-legal-v2 road network. Each stage includes every earlier change.",
        "",
        "| Stage | Flow | Travel time (s) | Queue | Delay | Throughput | Completion | Reward |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        readme.append(
            f"| {row['description']} | {row['flow']} | {row['travel_time_s']:.2f} | "
            f"{row['queue']:.4f} | {row['delay']:.4f} | {row['throughput']} | "
            f"{row['completion_pct']:.2f}% | {row['mean_reward']:.2f} |"
        )
    readme.extend([
        "",
        "Reward is only directly comparable within experiments sharing a reward definition.",
        "Traffic metrics should remain the primary comparison.",
    ])
    (OUTPUT / "README.md").write_text("\n".join(readme) + "\n")
    print(f"Wrote {csv_path}")


if __name__ == "__main__":
    main()
