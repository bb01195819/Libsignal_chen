#!/usr/bin/env python3
"""Build CityFlow signal phases directly from a SUMO net.xml program.

SUMO ``tlLogic`` phase states and controlled ``connection`` link indices are
the authority for movement permissions. The only additional phase is an
explicit empty clearance phase at index 0, required by LibSignal's CityFlow
adapter when an agent changes between SUMO-derived green phases.

When connections grouped into one CityFlow roadLink have different SUMO signal
states, only that roadLink is split by its complete phase-state signature.
Existing laneLink geometry is selected through the exact reversed
SUMO/CityFlow lane index mapping for those splits. Unambiguous roadLinks retain
their original, CityFlow-compatible laneLinks.
"""
import argparse
import copy
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import xml.etree.ElementTree as ET


GREEN_STATES = frozenset("Ggs")


def parse_sumo_signals(sumo_net, program_id="0"):
    root = ET.parse(sumo_net).getroot()
    programs = {}
    for logic in root.findall("tlLogic"):
        if logic.get("programID", "0") != program_id:
            continue
        tls_id = logic.get("id")
        if tls_id in programs:
            raise ValueError(f"Duplicate SUMO tlLogic {tls_id!r} program {program_id!r}")
        programs[tls_id] = [
            {"duration": float(phase.get("duration")), "state": phase.get("state", "")}
            for phase in logic.findall("phase")
        ]

    connections = defaultdict(list)
    for connection in root.findall("connection"):
        tls_id = connection.get("tl")
        if tls_id is None:
            continue
        connections[tls_id].append({
            "from": connection.get("from"),
            "to": connection.get("to"),
            "fromLane": connection.get("fromLane"),
            "toLane": connection.get("toLane"),
            "linkIndex": int(connection.get("linkIndex")),
        })
    return programs, connections


def _duration_number(value):
    return int(value) if value.is_integer() else value


def rebuild_signals(roadnet, programs, connections, clearance_time=5):
    result = copy.deepcopy(roadnet)
    source_by_id = {item["id"]: item for item in roadnet["intersections"]}
    roads_by_id = {item["id"]: item for item in roadnet["roads"]}
    changes = []
    roadlink_count = 0
    forbidden_count = 0
    split_count = 0
    removed_lane_links = 0

    for intersection in result["intersections"]:
        tls_id = intersection["id"]
        if intersection.get("virtual", False) or tls_id not in programs:
            continue

        phases = programs[tls_id]
        tls_connections = connections.get(tls_id, [])
        if not phases:
            raise ValueError(f"SUMO tlLogic {tls_id!r} has no phases")
        if not tls_connections:
            raise ValueError(f"SUMO tlLogic {tls_id!r} has no controlled connections")
        bad_indices = sorted({
            item["linkIndex"] for item in tls_connections
            if any(item["linkIndex"] >= len(phase["state"]) for phase in phases)
        })
        if bad_indices:
            raise ValueError(
                f"SUMO tlLogic {tls_id!r} connection indices exceed phase state: {bad_indices}"
            )

        output_roadlinks = []
        permission_masks = []
        mappings = []
        for source_roadlink_id, roadlink in enumerate(intersection.get("roadLinks", [])):
            matched = [
                item for item in tls_connections
                if item["from"] == roadlink["startRoad"] and item["to"] == roadlink["endRoad"]
            ]
            if not matched:
                raise ValueError(
                    f"CityFlow roadLink {tls_id}:{source_roadlink_id} "
                    f"{roadlink['startRoad']}->{roadlink['endRoad']} has no SUMO connection"
                )

            original_lane_links = {
                (item["startLaneIndex"], item["endLaneIndex"]): item
                for item in roadlink["laneLinks"]
            }
            groups = defaultdict(list)
            for connection in matched:
                index = connection["linkIndex"]
                permission_mask = tuple(
                    phase["state"][index] in GREEN_STATES for phase in phases
                )
                groups[permission_mask].append(connection)

            if len(groups) > 1:
                split_count += 1
            output_ids = []
            for permission_mask, group in sorted(
                groups.items(), key=lambda item: min(x["linkIndex"] for x in item[1])
            ):
                if len(groups) == 1:
                    lane_links = copy.deepcopy(roadlink["laneLinks"])
                else:
                    lane_links = []
                    seen_pairs = set()
                    for connection in sorted(group, key=lambda item: item["linkIndex"]):
                        pair = (
                            len(roads_by_id[roadlink["startRoad"]]["lanes"])
                            - 1 - int(connection["fromLane"]),
                            len(roads_by_id[roadlink["endRoad"]]["lanes"])
                            - 1 - int(connection["toLane"]),
                        )
                        if pair not in original_lane_links:
                            raise ValueError(
                                f"SUMO connection {tls_id}:{connection['linkIndex']} maps to "
                                f"missing CityFlow laneLink {source_roadlink_id}:{pair}"
                            )
                        if pair not in seen_pairs:
                            lane_links.append(copy.deepcopy(original_lane_links[pair]))
                            seen_pairs.add(pair)

                output_id = len(output_roadlinks)
                output_roadlink = copy.deepcopy(roadlink)
                output_roadlink["laneLinks"] = lane_links
                output_roadlinks.append(output_roadlink)
                permission_masks.append(permission_mask)
                output_ids.append(output_id)
                mappings.append({
                    "source_roadlink": source_roadlink_id,
                    "output_roadlink": output_id,
                    "from": roadlink["startRoad"],
                    "to": roadlink["endRoad"],
                    "sumo_link_indices": sorted({x["linkIndex"] for x in group}),
                    "green_sumo_phases": [
                        phase_id for phase_id, enabled in enumerate(permission_mask) if enabled
                    ],
                })
            removed_lane_links += len(roadlink["laneLinks"]) - sum(
                len(output_roadlinks[output_id]["laneLinks"]) for output_id in output_ids
            )

        converted = []
        covered = set()
        for phase_id, phase in enumerate(phases):
            available = [
                roadlink_id for roadlink_id, mask in enumerate(permission_masks)
                if mask[phase_id]
            ]
            covered.update(available)
            converted.append({
                "time": _duration_number(phase["duration"]),
                "availableRoadLinks": available,
            })

        forbidden = sorted(set(range(len(output_roadlinks))) - covered)
        forbidden_mappings = [
            mapping for mapping in mappings
            if mapping["output_roadlink"] in forbidden
        ]
        intersection["roadLinks"] = output_roadlinks
        intersection["trafficLight"]["roadLinkIndices"] = list(range(len(output_roadlinks)))
        intersection["trafficLight"]["lightphases"] = [
            {"time": clearance_time, "availableRoadLinks": []}, *converted
        ]
        roadlink_count += len(output_roadlinks)
        forbidden_count += len(forbidden)
        changes.append({
            "intersection": tls_id,
            "source_cityflow_phase_count": len(
                source_by_id[tls_id]["trafficLight"].get("lightphases", [])
            ),
            "sumo_phase_count": len(phases),
            "output_phase_count": len(converted) + 1,
            "forbidden_roadlinks": forbidden,
            "forbidden_mappings": forbidden_mappings,
            "roadlink_mappings": mappings,
        })

    return result, {
        "controlled_intersections": len(changes),
        "mapped_roadlinks": roadlink_count,
        "preserved_forbidden_roadlinks": forbidden_count,
        "split_source_roadlinks": split_count,
        "removed_spurious_lane_links": removed_lane_links,
        "changes": changes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--sumo-net", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--sumo-program", default="0")
    parser.add_argument("--clearance-time", default=5, type=int)
    args = parser.parse_args()
    if args.clearance_time <= 0:
        raise ValueError("--clearance-time must be positive")
    if len({p.resolve() for p in (args.source, args.sumo_net, args.output, args.report)}) != 4:
        raise ValueError("Source, SUMO net, output and report must be different files")

    source_bytes = args.source.read_bytes()
    sumo_bytes = args.sumo_net.read_bytes()
    roadnet = json.loads(source_bytes)
    programs, connections = parse_sumo_signals(args.sumo_net, args.sumo_program)
    result, summary = rebuild_signals(
        roadnet, programs, connections, clearance_time=args.clearance_time
    )
    payload = json.dumps(result, separators=(",", ":")).encode() + b"\n"
    report = {
        "source_cityflow": str(args.source),
        "source_sumo": str(args.sumo_net),
        "output": str(args.output),
        "sumo_program": args.sumo_program,
        "clearance_time": args.clearance_time,
        "cityflow_source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "sumo_source_sha256": hashlib.sha256(sumo_bytes).hexdigest(),
        "output_sha256": hashlib.sha256(payload).hexdigest(),
        **summary,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(payload)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "changes"}, indent=2))


if __name__ == "__main__":
    main()
