#!/usr/bin/env python3
"""Create a non-destructive Xuancheng roadnet patch for a demanded movement.

The original trajectories contain 98 occurrences (2023-04-01 through 07) of
34180200732 -> 34180200728.  This is roadLink 11 at junction
34180200000236, but it is missing from every traffic-light phase.  The same
physical outbound direction is served by roadLink 14 in phase 1, so this
patch adds 11 to phase 1 only.  The two roadLinks that are absent from the
original trajectories remain unavailable.
"""

import argparse
import json
from pathlib import Path


JUNCTION = "34180200000236"
PHASE = 1
ROAD_LINK = 11


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path,
        default=Path("data/raw_data/xuancheng/roadnet_xuancheng250319.json"),
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path(
            "data/raw_data/xuancheng/roadnet_xuancheng250319_signal_legal_v2.json"
        ),
    )
    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite: {args.output}")
    roadnet = json.loads(args.source.read_text())
    intersection = next(
        item for item in roadnet["intersections"] if item["id"] == JUNCTION
    )
    link = intersection["roadLinks"][ROAD_LINK]
    if (link["startRoad"], link["endRoad"]) != ("34180200732", "34180200728"):
        raise AssertionError("Unexpected roadLink at configured junction/index")
    phase = intersection["trafficLight"]["lightphases"][PHASE]
    available = phase["availableRoadLinks"]
    if ROAD_LINK not in available:
        available.append(ROAD_LINK)
        available.sort()
    args.output.write_text(json.dumps(roadnet, separators=(",", ":")))
    print(json.dumps({
        "source": str(args.source), "output": str(args.output),
        "junction": JUNCTION, "phase": PHASE, "added_roadLink": ROAD_LINK,
        "movement": [link["startRoad"], link["endRoad"]],
        "availableRoadLinks": available,
    }, indent=2))


if __name__ == "__main__":
    main()
