#!/usr/bin/env python3
"""Split one daily Xuancheng CityFlow flow into requested one-hour staging files."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--stage-dir", required=True, type=Path)
    parser.add_argument("--hours", required=True, nargs="+", type=int)
    args = parser.parse_args()

    requested = set(args.hours)
    buckets = {hour: [] for hour in requested}
    for vehicle in json.loads(args.source.read_text()):
        hour = vehicle["startTime"] // 3600
        if hour in requested:
            shifted = vehicle.copy()
            shifted["startTime"] -= hour * 3600
            shifted["endTime"] -= hour * 3600
            buckets[hour].append(shifted)

    args.stage_dir.mkdir(parents=True, exist_ok=True)
    for hour, vehicles in buckets.items():
        (args.stage_dir / f"hour{hour:02d}.json").write_text(json.dumps(vehicles))
        print(f"hour={hour:02d} raw={len(vehicles)}")


if __name__ == "__main__":
    main()
