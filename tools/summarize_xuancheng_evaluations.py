#!/usr/bin/env python3
"""Convert the batch evaluator log into raw and grouped CSV results."""

import csv
import re
import statistics
import sys
from pathlib import Path


RUN = re.compile(r"^RUN model=(\S+) date=(\S+) seed=(\d+)$")
METRICS = re.compile(
    r"Final Travel Time is ([\d.]+), mean rewards: ([\-\d.]+), "
    r"queue: ([\d.]+), delay: ([\d.]+), throughput: (\d+)"
)
FIELDS = ("travel_time", "reward", "queue", "delay", "throughput")


def main(log_path, output_dir):
    current = None
    rows = []
    for line in Path(log_path).read_text().splitlines():
        match = RUN.match(line)
        if match:
            current = dict(zip(("model", "date", "seed"), match.groups()))
            continue
        match = METRICS.search(line)
        if match and current:
            row = current | dict(zip(FIELDS, map(float, match.groups())))
            rows.append(row)
            current = None

    if len(rows) != 18:
        raise RuntimeError(f"Expected 18 completed evaluations, found {len(rows)}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "raw_results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=("model", "date", "seed", *FIELDS))
        writer.writeheader()
        writer.writerows(rows)

    summary = []
    for model in sorted({row["model"] for row in rows}):
        for date in sorted({row["date"] for row in rows}):
            group = [row for row in rows if row["model"] == model and row["date"] == date]
            result = {"model": model, "date": date, "runs": len(group)}
            for field in FIELDS:
                values = [row[field] for row in group]
                result[f"{field}_mean"] = statistics.mean(values)
                result[f"{field}_std"] = statistics.stdev(values)
            summary.append(result)
    columns = ("model", "date", "runs", *(item for field in FIELDS for item in (f"{field}_mean", f"{field}_std")))
    with (output_dir / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main(*sys.argv[1:])
