#!/usr/bin/env python3
"""Extract PPO train/test rewards and convergence summaries from LibSignal logs."""

from __future__ import annotations

import csv
import re
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).resolve().parent
LOGS = {
    "h07": ROOT / "data/output_data/tsc/batch/xuancheng_ppo_0403h07_seed0_200ep.log",
    "h20": ROOT / "data/output_data/tsc/batch/xuancheng_ppo_0403h20_seed0_200ep.log",
}
TRAIN = re.compile(r"\(INFO\): step:3600/3600,.*?rewards:([-+0-9.eE]+)")
TEST = re.compile(r"\(INFO\): Test step:(\d+)/200,.*?rewards:([-+0-9.eE]+)")


def trailing_mean(values: list[float], width: int = 10) -> list[float]:
    return [sum(values[max(0, i - width + 1):i + 1]) /
            len(values[max(0, i - width + 1):i + 1]) for i in range(len(values))]


def slope(values: list[float], start: int) -> float:
    ys = values[start:]
    xs = list(range(start, len(values)))
    x_mean, y_mean = statistics.mean(xs), statistics.mean(ys)
    return (sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) /
            sum((x - x_mean) ** 2 for x in xs))


def parse(path: Path) -> tuple[list[float], list[float]]:
    train, test_by_episode = [], {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = TRAIN.search(line)
        if match:
            train.append(float(match.group(1)))
        match = TEST.search(line)
        if match:
            test_by_episode[int(match.group(1))] = float(match.group(2))
    if len(train) != 200 or sorted(test_by_episode) != list(range(200)):
        raise ValueError(f"expected 200 train and test rewards in {path}")
    return train, [test_by_episode[i] for i in range(200)]


def main() -> None:
    summaries = []
    for hour, path in LOGS.items():
        train, test = parse(path)
        train_ma, test_ma = trailing_mean(train), trailing_mean(test)
        destination = OUTPUT / f"ppo_{hour}_rewards.dat"
        with destination.open("w", encoding="utf-8", newline="") as stream:
            stream.write("# episode train_reward test_reward train_ma10 test_ma10\n")
            for episode, row in enumerate(zip(train, test, train_ma, test_ma)):
                stream.write(f"{episode} {row[0]:.9f} {row[1]:.9f} {row[2]:.9f} {row[3]:.9f}\n")
        for split, values, moving in (("train", train, train_ma), ("test", test, test_ma)):
            best_episode = max(range(len(moving)), key=moving.__getitem__)
            summaries.append({
                "flow": hour,
                "split": split,
                "first20_mean": statistics.mean(values[:20]),
                "previous20_mean": statistics.mean(values[-40:-20]),
                "last20_mean": statistics.mean(values[-20:]),
                "last20_std": statistics.pstdev(values[-20:]),
                "last50_slope_per_episode": slope(values, 150),
                "best_ma10_episode": best_episode,
                "best_ma10_reward": moving[best_episode],
                "final_ma10_reward": moving[-1],
            })

    with (OUTPUT / "ppo_reward_summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)


if __name__ == "__main__":
    main()
