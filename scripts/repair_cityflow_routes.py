#!/usr/bin/env python3
"""Repair sparse CityFlow routes using the directed roadLink graph.

The Xuancheng AVI-derived routes contain observed road IDs, but consecutive
observations are often not adjacent in the CityFlow network.  This utility
keeps those observations as ordered anchors and inserts a shortest legal road
sequence between every pair.  Flows with an unreachable pair are dropped.
"""

import argparse
import heapq
import json
import math
from pathlib import Path


def road_length(road):
    points = road.get("points", [])
    return sum(
        math.hypot(b["x"] - a["x"], b["y"] - a["y"])
        for a, b in zip(points, points[1:])
    ) or 1.0


def build_graph(roadnet, require_signal_green=False):
    roads = {road["id"]: road for road in roadnet["roads"]}
    graph = {road_id: [] for road_id in roads}
    excluded_unserved = []
    for intersection in roadnet["intersections"]:
        links = intersection.get("roadLinks", [])
        phases = intersection.get("trafficLight", {}).get("lightphases", [])
        served = set().union(*(set(p.get("availableRoadLinks", [])) for p in phases)) if phases else set()
        controlled = len(phases) > 1
        for link_index, link in enumerate(links):
            start = link["startRoad"]
            end = link["endRoad"]
            signal_permits = not require_signal_green or not controlled or link_index in served
            if start in roads and end in roads and link.get("laneLinks") and signal_permits:
                graph[start].append(end)
            elif require_signal_green and controlled and link_index not in served:
                excluded_unserved.append((intersection["id"], link_index, start, end))
    lengths = {road_id: road_length(road) for road_id, road in roads.items()}
    return roads, graph, lengths, excluded_unserved


def shortest_path(start, target, graph, lengths, cache):
    key = (start, target)
    if key in cache:
        return cache[key]
    if start == target:
        cache[key] = [start]
        return cache[key]

    queue = [(0.0, start)]
    distance = {start: 0.0}
    previous = {}
    while queue:
        cost, current = heapq.heappop(queue)
        if cost != distance[current]:
            continue
        if current == target:
            break
        for following in graph[current]:
            new_cost = cost + lengths[following]
            if new_cost < distance.get(following, float("inf")):
                distance[following] = new_cost
                previous[following] = current
                heapq.heappush(queue, (new_cost, following))

    if target not in distance:
        cache[key] = None
        return None
    path = [target]
    while path[-1] != start:
        path.append(previous[path[-1]])
    path.reverse()
    cache[key] = path
    return path


def repair_route(route, roads, graph, lengths, cache, od_only=False):
    anchors = []
    for road_id in route:
        if road_id not in roads:
            return None, "missing_road"
        if not anchors or anchors[-1] != road_id:
            anchors.append(road_id)
    if len(anchors) < 2:
        return None, "too_short"

    if od_only:
        repaired = shortest_path(anchors[0], anchors[-1], graph, lengths, cache)
        if not repaired:
            return None, "unreachable"
        return repaired, None

    repaired = [anchors[0]]
    for start, target in zip(anchors, anchors[1:]):
        if target in graph[start]:
            segment = [start, target]
        else:
            segment = shortest_path(start, target, graph, lengths, cache)
        if not segment:
            return None, "unreachable"
        repaired.extend(segment[1:])
    return repaired, None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--roadnet", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--od-only",
        action="store_true",
        help="Preserve only origin/destination anchors and rebuild a simple shortest path",
    )
    parser.add_argument(
        "--require-signal-green",
        action="store_true",
        help="Exclude controlled roadLinks that are red in every signal phase",
    )
    args = parser.parse_args()

    roadnet = json.loads(args.roadnet.read_text())
    flows = json.loads(args.input.read_text())
    roads, graph, lengths, excluded_unserved = build_graph(
        roadnet, require_signal_green=args.require_signal_green
    )
    cache = {}
    repaired_flows = []
    changed = 0
    dropped = {"missing_road": 0, "too_short": 0, "unreachable": 0}

    for flow in flows:
        repaired, reason = repair_route(
            flow.get("route", []), roads, graph, lengths, cache, args.od_only
        )
        if repaired is None:
            dropped[reason] += 1
            continue
        updated = dict(flow)
        if repaired != flow["route"]:
            changed += 1
        updated["route"] = repaired
        repaired_flows.append(updated)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(repaired_flows, separators=(",", ":")))
    print(
        json.dumps(
            {
                "input": len(flows),
                "output": len(repaired_flows),
                "changed": changed,
                "dropped": dropped,
                "cached_pairs": len(cache),
                "excluded_unserved_roadlinks": len(excluded_unserved),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
