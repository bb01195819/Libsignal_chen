#!/usr/bin/env python3
"""Create signal-legal copies of every Xuancheng flow that needs repair.

Original files are never overwritten. Only trips that traverse a controlled
roadLink absent from every source signal phase are rerouted; all other trip
records and routes remain byte-for-byte equivalent after JSON decoding.
"""

import argparse
import json
from pathlib import Path

from repair_cityflow_routes import build_graph, repair_route


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--directory", type=Path, default=Path("data/raw_data/xuancheng")
    )
    parser.add_argument(
        "--roadnet", type=Path,
        default=Path("data/raw_data/xuancheng/roadnet_xuancheng250319.json"),
    )
    parser.add_argument(
        "--report", type=Path,
        default=Path(
            "data/raw_data/xuancheng/signal_legal_flow_repair_report.json"
        ),
    )
    parser.add_argument(
        "--suffix", default="_signal_legal",
        help="Suffix for newly created repaired flows (default: %(default)s).",
    )
    parser.add_argument(
        "--copy-all", action="store_true",
        help="Also emit a copy for sources that need no route changes.",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Allow replacing files bearing the requested generated suffix.",
    )
    args = parser.parse_args()
    if not args.directory.is_dir():
        raise FileNotFoundError(f"Flow directory does not exist: {args.directory}")

    roadnet = json.loads(args.roadnet.read_text())
    roads, graph, lengths, excluded = build_graph(
        roadnet, require_signal_green=True
    )
    forbidden_pairs = {(start, end) for _, _, start, end in excluded}
    if not forbidden_pairs:
        raise RuntimeError("Roadnet contains no permanently unserved roadLinks")

    cache = {}
    reports = []
    for source in sorted(args.directory.glob("flow*.json")):
        # Never use an already generated signal-legal variant as a source.
        if "signal_legal" in source.stem:
            continue
        flows = json.loads(source.read_text())
        affected = []
        for index, flow in enumerate(flows):
            route = flow.get("route", [])
            if any(pair in forbidden_pairs for pair in zip(route, route[1:])):
                affected.append(index)
        if not affected and not args.copy_all:
            continue

        output = source.with_name(source.stem + args.suffix + ".json")
        if output.exists() and not args.overwrite:
            raise FileExistsError(
                f"Refusing to overwrite existing signal-legal flow: {output}"
            )

        repaired_flows = list(flows)
        for index in affected:
            original = flows[index]
            repaired, reason = repair_route(
                original.get("route", []), roads, graph, lengths, cache,
                od_only=True,
            )
            if repaired is None:
                raise RuntimeError(
                    f"{source.name} trip {index} cannot be repaired: {reason}"
                )
            updated = dict(original)
            updated["route"] = repaired
            repaired_flows[index] = updated

        # Validate count, OD and permanent-red transitions before writing.
        if len(repaired_flows) != len(flows):
            raise AssertionError(f"Trip count changed for {source}")
        for index, (before, after) in enumerate(zip(flows, repaired_flows)):
            if before.get("route", [])[:1] != after.get("route", [])[:1] or \
                    before.get("route", [])[-1:] != after.get("route", [])[-1:]:
                raise AssertionError(f"OD changed for {source.name} trip {index}")
            if any(pair in forbidden_pairs
                   for pair in zip(after.get("route", []), after.get("route", [])[1:])):
                raise AssertionError(
                    f"Forbidden turn remains in {source.name} trip {index}"
                )

        output.write_text(json.dumps(repaired_flows, separators=(",", ":")))
        reports.append({
            "source": source.name,
            "output": output.name,
            "trips": len(flows),
            "rerouted": len(affected),
            "dropped": 0,
        })
        print(json.dumps(reports[-1], sort_keys=True), flush=True)

    report = {
        "roadnet": str(args.roadnet),
        "forbidden_transitions": [list(pair) for pair in sorted(forbidden_pairs)],
        "files_created": len(reports),
        "trips_rerouted": sum(item["rerouted"] for item in reports),
        "files": reports,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items()
                      if key != "files"}, sort_keys=True))


if __name__ == "__main__":
    main()
