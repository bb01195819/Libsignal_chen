#!/usr/bin/env python3
"""Plot training metrics for the completed Xuancheng 4/3 h20 single-flow run."""

from __future__ import annotations

import re
import csv
from pathlib import Path



ROOT = Path(__file__).resolve().parents[2]
LOG_PATH = ROOT / "data/output_data/tsc/batch/xuancheng_graph_lane_max_reward_0403h20_seed0_200.log"
OUTPUT_DIR = Path(__file__).resolve().parent

STEP_RE = re.compile(r"completion:(?P<completed>\d+)/(?P<demand>\d+) \((?P<pct>[\d.]+)%\)")
EPISODE_RE = re.compile(
    r"episode:(?P<episode>\d+)/200, real avg travel time:(?P<travel>[\d.]+)"
)


def rolling_mean(values: list[float], window: int = 15) -> list[float]:
    """Trailing mean that does not pad or extrapolate observations."""
    output: list[float] = []
    for index in range(len(values)):
        chunk = values[max(0, index - window + 1) : index + 1]
        output.append(sum(chunk) / len(chunk))
    return output


def load_training_metrics(path: Path) -> tuple[list[int], list[float], list[float]]:
    """Match each per-episode completion line to its following episode line."""
    rows: list[tuple[int, float, float]] = []
    completion_pct: float | None = None
    for line in path.read_text(encoding="utf-8").splitlines():
        step_match = STEP_RE.search(line)
        if step_match:
            completion_pct = float(step_match.group("pct"))
            continue
        episode_match = EPISODE_RE.search(line)
        if episode_match and completion_pct is not None:
            rows.append(
                (
                    int(episode_match.group("episode")),
                    completion_pct,
                    float(episode_match.group("travel")),
                )
            )
            completion_pct = None

    episodes = [row[0] for row in rows]
    completion = [row[1] for row in rows]
    travel_time = [row[2] for row in rows]
    if episodes != list(range(200)):
        raise ValueError(f"Expected complete episodes 0-199; found {episodes}")
    return episodes, completion, travel_time


def save_chart_data(episodes: list[int], completion: list[float], travel_time: list[float]) -> None:
    """Write reviewed values plus trailing means for the companion Gnuplot chart."""
    with (OUTPUT_DIR / "h20_single_flow_training_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "episode",
                "completion_pct",
                "travel_time_s",
                "completion_pct_ma15",
                "travel_time_s_ma15",
            ]
        )
        for row in zip(episodes, completion, travel_time, rolling_mean(completion), rolling_mean(travel_time)):
            writer.writerow(row)


def main() -> None:
    episodes, completion, travel_time = load_training_metrics(LOG_PATH)
    save_chart_data(episodes, completion, travel_time)


if __name__ == "__main__":
    main()
