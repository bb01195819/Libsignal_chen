#!/usr/bin/env python3
"""Build and validate continuous, signal-legal Xuancheng hourly flows.

Inputs are the hourly ``*_cityflow_valid_signal_legal_v2.json`` files.  Each
trip keeps its original record, departure time, origin, and destination, while
its route is rebuilt as the shortest path in the signal-legal-v2 road graph.
Controlled movements that are absent from every signal phase are excluded.

Existing outputs are never overwritten unless ``--overwrite`` is supplied;
they are still validated against their corresponding input.
"""

import argparse
import json
import re
from pathlib import Path

from repair_cityflow_routes import build_graph, repair_route


SOURCE_RE = re.compile(
    r"^flow_2023_04_\d{2}_(?:hour\d{2}|first_hour)"
    r"_cityflow_valid_signal_legal_v2\.json$"
)
SOURCE_SUFFIX = "_cityflow_valid_signal_legal_v2.json"
OUTPUT_SUFFIX = "_cityflow_od_repaired_signal_legal_v2.json"


def output_for(source: Path) -> Path:
    if not source.name.endswith(SOURCE_SUFFIX):
        raise ValueError(f"Unexpected source name: {source.name}")
    return source.with_name(source.name[: -len(SOURCE_SUFFIX)] + OUTPUT_SUFFIX)


def validate_flows(source_flows, output_flows, graph):
    graph_pairs = {(start, end) for start, ends in graph.items() for end in ends}
    if len(source_flows) != len(output_flows):
        raise AssertionError(
            f"trip count changed: {len(source_flows)} -> {len(output_flows)}"
        )

    invalid_adjacencies = 0
    od_mismatches = 0
    too_short = 0
    for before, after in zip(source_flows, output_flows):
        before_route = before.get("route", [])
        after_route = after.get("route", [])
        if len(after_route) < 2:
            too_short += 1
        if before_route[:1] != after_route[:1] or before_route[-1:] != after_route[-1:]:
            od_mismatches += 1
        invalid_adjacencies += sum(
            pair not in graph_pairs for pair in zip(after_route, after_route[1:])
        )

    if too_short or od_mismatches or invalid_adjacencies:
        raise AssertionError(
            "validation failed: "
            f"too_short={too_short}, od_mismatches={od_mismatches}, "
            f"invalid_or_signal_illegal_adjacencies={invalid_adjacencies}"
        )
    return {
        "trips": len(output_flows),
        "too_short": too_short,
        "od_mismatches": od_mismatches,
        "invalid_or_signal_illegal_adjacencies": invalid_adjacencies,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--directory", type=Path, default=Path("data/raw_data/xuancheng")
    )
    parser.add_argument(
        "--roadnet",
        type=Path,
        default=Path(
            "data/raw_data/xuancheng/"
            "roadnet_xuancheng250319_signal_legal_v2.json"
        ),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path(
            "data/raw_data/xuancheng/"
            "hourly_od_signal_legal_v2_repair_report.json"
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    roadnet = json.loads(args.roadnet.read_text())
    roads, graph, lengths, excluded = build_graph(
        roadnet, require_signal_green=True
    )
    cache = {}
    sources = sorted(
        path
        for path in args.directory.glob("*_cityflow_valid_signal_legal_v2.json")
        if SOURCE_RE.match(path.name)
    )
    if not sources:
        raise RuntimeError("No hourly signal-legal-v2 source flows found")

    file_reports = []
    for source in sources:
        output = output_for(source)
        source_flows = json.loads(source.read_text())
        status = "validated_existing"
        changed = None

        if args.overwrite or not output.exists():
            repaired_flows = []
            changed = 0
            for index, flow in enumerate(source_flows):
                repaired, reason = repair_route(
                    flow.get("route", []), roads, graph, lengths, cache,
                    od_only=True,
                )
                if repaired is None:
                    raise RuntimeError(
                        f"{source.name} trip {index} cannot be repaired: {reason}"
                    )
                updated = dict(flow)
                updated["route"] = repaired
                changed += repaired != flow.get("route", [])
                repaired_flows.append(updated)

            validation = validate_flows(source_flows, repaired_flows, graph)
            temporary = output.with_suffix(output.suffix + ".tmp")
            temporary.write_text(json.dumps(repaired_flows, separators=(",", ":")))
            temporary.replace(output)
            status = "repaired"
        else:
            repaired_flows = json.loads(output.read_text())
            validation = validate_flows(source_flows, repaired_flows, graph)

        item = {
            "source": source.name,
            "output": output.name,
            "status": status,
            "changed": changed,
            **validation,
        }
        file_reports.append(item)
        print(json.dumps(item, sort_keys=True), flush=True)

    report = {
        "roadnet": str(args.roadnet),
        "files": len(file_reports),
        "repaired_files": sum(item["status"] == "repaired" for item in file_reports),
        "validated_existing_files": sum(
            item["status"] == "validated_existing" for item in file_reports
        ),
        "trips": sum(item["trips"] for item in file_reports),
        "od_mismatches": sum(item["od_mismatches"] for item in file_reports),
        "invalid_or_signal_illegal_adjacencies": sum(
            item["invalid_or_signal_illegal_adjacencies"] for item in file_reports
        ),
        "excluded_permanently_red_roadlinks": [
            {
                "intersection": intersection,
                "road_link_index": index,
                "start_road": start,
                "end_road": end,
            }
            for intersection, index, start, end in excluded
        ],
        "file_reports": file_reports,
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "file_reports"}, sort_keys=True))


if __name__ == "__main__":
    main()
