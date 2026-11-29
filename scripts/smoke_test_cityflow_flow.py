#!/usr/bin/env python3
"""Run one CityFlow demand file for a fixed number of simulation steps."""

import argparse
import json
import tempfile
from pathlib import Path

import cityflow


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--flow", required=True)
    parser.add_argument(
        "--roadnet",
        default="data/raw_data/xuancheng/roadnet_xuancheng250319.json",
    )
    parser.add_argument("--steps", type=int, default=3600)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    config = {
        "interval": 1.0,
        "seed": 0,
        "dir": "data/",
        "roadnetFile": args.roadnet.removeprefix("data/"),
        "flowFile": args.flow.removeprefix("data/"),
        "rlTrafficLight": True,
        "saveReplay": False,
        "roadnetLogFile": "/tmp/xuancheng_smoke_roadnet.json",
        "replayLogFile": "/tmp/xuancheng_smoke_replay.txt",
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json") as handle:
        json.dump(config, handle)
        handle.flush()
        engine = cityflow.Engine(handle.name, thread_num=args.threads)
        for _ in range(args.steps):
            engine.next_step()
        print(
            json.dumps(
                {
                    "flow": args.flow,
                    "steps": args.steps,
                    "average_travel_time": engine.get_average_travel_time(),
                },
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    main()
