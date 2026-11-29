"""Dependency-light CityFlow observations for movement policy distillation.

This is an explicitly *Unicorn-inspired* adapter, not its detector implementation.
One token is a unique (incoming lane, outgoing lane) link. Queue and moving
counts cover the entire lane, including shared-turn demand repeated for each
link; they do not identify the vehicles taking an individual turn. Occupancy is
the bounded proxy ``vehicle_count * 5 m / lane_length``, not ILD time occupancy.
Lengths use the road's complete centreline polyline without intersection-width
trimming. These conventions are recorded in every observation's metadata.

Only the input ``world`` object needs to be CityFlow-compatible. Importing this
module does not import CityFlow, LibSignal's registry, agents, or torch.
"""

from collections import deque
from copy import deepcopy
import math
from numbers import Integral

import numpy as np

from . import FEATURE_SCHEMA


STATE_FEATURES = (
    "current_movement_activation", "queue_in_storage_ratio",
    "queue_out_storage_ratio", "moving_in_storage_ratio",
    "moving_out_storage_ratio", "occupancy_in_proxy",
    "occupancy_out_proxy", "downstream_signal",
)


def _index(value, size, label):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{label} must be an integer, got {value!r}")
    value = int(value)
    if not 0 <= value < size:
        raise ValueError(f"{label} {value} outside [0, {size})")
    return value


def _positive(value, label):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{label} must be finite and positive")
    return value


class CityFlowMovementAdapter:
    """Encode a frozen decision state, retaining history once per decision step.

    ``observe`` returns JSON-serializable lists, in the exact action order of
    ``world.id2intersection[iid].phases``. Call ``reset`` after every simulator
    episode reset, including when episode steps are again zero. A repeated
    ``observe(iid, step=...)`` returns that cached snapshot and never appends a
    second history frame. History is initially short rather than zero padded;
    the training collator handles variable history lengths.

    The default phase mask includes every controllable phase; a caller may
    supply the operationally legal mask (for example minimum-green rules).
    All-yellow phases stay outside the action set and are managed by World.
    Nevertheless actual movement activation comes from ``_current_phase``;
    clearance phases may legally keep right turns green.
    """

    def __init__(self, world, history_length=4, action_interval_seconds=10.0):
        if (isinstance(history_length, bool) or
                not isinstance(history_length, Integral) or history_length < 1):
            raise ValueError("history_length must be a positive integer")
        self.world = world
        self.history_length = int(history_length)
        self.action_interval_seconds = _positive(
            action_interval_seconds, "action_interval_seconds")
        self.nodes = self._unique_by_id(world.roadnet["intersections"], "intersection")
        self.roads = self._unique_by_id(world.roadnet["roads"], "road")
        self.lanes = {}
        for road_id, road in self.roads.items():
            points = road["points"]
            length = sum(math.hypot(float(b["x"]) - float(a["x"]),
                                    float(b["y"]) - float(a["y"]))
                         for a, b in zip(points, points[1:]))
            length = _positive(length, f"road {road_id} length")
            for lane_index, lane in enumerate(road["lanes"]):
                lane_id = f"{road_id}_{lane_index}"
                self.lanes[lane_id] = {
                    "length": length,
                    "speed": _positive(lane["maxSpeed"], f"lane {lane_id} maxSpeed"),
                    "road": road_id,
                }
            if road["startIntersection"] not in self.nodes or road["endIntersection"] not in self.nodes:
                raise ValueError(f"Road {road_id} references an unknown intersection")
        self.layouts = {iid: self._layout(iid, inter)
                        for iid, inter in world.id2intersection.items()}
        self.reset()

    @staticmethod
    def _unique_by_id(items, label):
        result = {}
        for item in items:
            if item["id"] in result:
                raise ValueError(f"Duplicate {label} ID {item['id']}")
            result[item["id"]] = item
        return result

    def _roadlink_lanes(self, iid, roadlink):
        incoming = self.roads[roadlink["startRoad"]]
        outgoing = self.roads[roadlink["endRoad"]]
        if incoming["endIntersection"] != iid or outgoing["startIntersection"] != iid:
            raise ValueError(f"{iid}: roadLink endpoints do not match intersection")
        links = []
        for link in roadlink["laneLinks"]:
            start = _index(link["startLaneIndex"], len(incoming["lanes"]), "startLaneIndex")
            end = _index(link["endLaneIndex"], len(outgoing["lanes"]), "endLaneIndex")
            links.append((f"{incoming['id']}_{start}", f"{outgoing['id']}_{end}"))
        return links

    def _raw_phase_links(self, iid, phase_id):
        node = self.nodes[iid]
        phases = node["trafficLight"]["lightphases"]
        phase_id = _index(phase_id, len(phases), f"{iid} simulator phase")
        result = set()
        for roadlink_id in phases[phase_id]["availableRoadLinks"]:
            index = _index(roadlink_id, len(node["roadLinks"]), f"{iid} roadLink index")
            result.update(self._roadlink_lanes(iid, node["roadLinks"][index]))
        return result

    def _layout(self, iid, inter):
        node = self.nodes[iid]
        movements = []
        for roadlink in node["roadLinks"]:
            for pair in self._roadlink_lanes(iid, roadlink):
                if pair not in movements:
                    movements.append(pair)
        if not movements:
            raise ValueError(f"{iid}: an intersection needs at least one lane-link movement")
        phases = [_index(p, len(node["trafficLight"]["lightphases"]), f"{iid} phase")
                  for p in inter.phases]
        if not phases or len(set(phases)) != len(phases):
            raise ValueError(f"{iid}: controllable phase IDs must be nonempty and unique")
        if len(inter.phase_available_lanelinks) != len(phases):
            raise ValueError(f"{iid}: phase_available_lanelinks does not align with phases")
        phase_movements = []
        for action, phase in enumerate(phases):
            active = self._raw_phase_links(iid, phase)
            declared = {tuple(link) for link in inter.phase_available_lanelinks[action]}
            if declared != active:
                raise ValueError(f"{iid}: phase {phase} simulator/agent lane-link mismatch")
            # Preserve even empty/all-red candidates present in the existing
            # World action set. Dropping them would misalign teacher Q indices.
            phase_movements.append([int(pair in active) for pair in movements])
        incoming = sorted({f"{road['id']}_{k}"
                           for road in self.roads.values() if road["endIntersection"] == iid
                           for k in range(len(road["lanes"]))})
        outgoing = sorted({f"{road['id']}_{k}"
                           for road in self.roads.values() if road["startIntersection"] == iid
                           for k in range(len(road["lanes"]))})
        if not incoming or not outgoing:
            raise ValueError(f"{iid}: topology needs incoming and outgoing lanes")
        mean = lambda lane_ids, key: sum(self.lanes[lane][key] for lane in lane_ids) / len(lane_ids)
        return {
            "movements": movements,
            "phase_ids": phases,
            "phase_movements": phase_movements,
            "movement_static": [[self.lanes[a]["length"] / 100.0,
                                 self.lanes[b]["length"] / 100.0,
                                 self.lanes[a]["speed"] / 15.0,
                                 self.lanes[b]["speed"] / 15.0] for a, b in movements],
            "topology": [mean(incoming, "length") / 100.0,
                         mean(incoming, "speed") / 15.0, len(incoming) / 10.0,
                         len(movements) / 20.0, mean(outgoing, "length") / 100.0,
                         mean(outgoing, "speed") / 15.0, len(outgoing) / 10.0],
        }

    def reset(self):
        """Clear only adapter history; the caller owns simulator episode resets."""
        self._history = {iid: deque(maxlen=self.history_length) for iid in self.layouts}
        self._last_step = {}
        self._last_time = {}
        self._cached = {}

    def _time(self):
        clock = getattr(self.world.eng, "get_current_time", None)
        return float(clock()) if clock is not None else None

    def _active_links(self, iid):
        return self._raw_phase_links(iid, self.world.id2intersection[iid]._current_phase)

    def _downstream_signal(self, lane):
        """Static C_out: downstream signal control, not its current green U."""
        downstream = self.roads[self.lanes[lane]["road"]]["endIntersection"]
        if downstream in self.world.id2intersection:
            return float(any(start == lane
                             for roadlink in self.nodes[downstream]["roadLinks"]
                             for start, _ in self._roadlink_lanes(downstream, roadlink)))
        # Virtual boundaries and fixed/uncontrolled nodes have no RL signal
        # controller in this adapter. C is static; neighbor actions are absent.
        return 0.0

    def observe(self, intersection_id, step, lane_count=None,
                lane_waiting_count=None, phase_mask=None):
        """Capture before teachers act; supplied lane counts must share this instant.

        Missing required lane measurements raise instead of silently becoming
        zeros. Counts are divided by storage ``max(length / 7.5 m, 1)``;
        moving count is total minus queued. Ratios may exceed one, preserving
        exceptional saturation. Occupancy alone is clipped to [0, 1].
        """
        iid = intersection_id
        if isinstance(step, bool) or not isinstance(step, Integral) or step < 0:
            raise ValueError("step must be a nonnegative integer")
        step = int(step)
        layout = self.layouts[iid]
        if phase_mask is None:
            mask = [True] * len(layout["phase_ids"])
        else:
            mask = list(phase_mask)
            if len(mask) != len(layout["phase_ids"]) or any(not isinstance(x, (bool, np.bool_)) for x in mask):
                raise ValueError("phase_mask must contain one boolean per local action")
            mask = [bool(x) for x in mask]
        if not any(mask):
            raise ValueError("At least one candidate phase must be legal")
        now = self._time()
        if iid in self._last_step and step < self._last_step[iid]:
            raise ValueError("Decision step went backwards: call adapter.reset() at episode start")
        if iid in self._last_step and step == self._last_step[iid]:
            if now != self._last_time[iid]:
                raise ValueError("Same decision step requested after simulator advanced")
            result = deepcopy(self._cached[iid])
            result["phase_mask"] = mask
            return result
        if iid in self._last_time and now is not None and now < self._last_time[iid]:
            raise ValueError("Simulator time went backwards: call adapter.reset() at episode start")
        counts = (self.world.eng.get_lane_vehicle_count() if lane_count is None else lane_count)
        queues = (self.world.eng.get_lane_waiting_vehicle_count()
                  if lane_waiting_count is None else lane_waiting_count)
        features = {}
        for lane in {lane for pair in layout["movements"] for lane in pair}:
            if lane not in counts or lane not in queues:
                raise ValueError(f"Missing lane count/waiting measurement for {lane}")
            n, q = float(counts[lane]), float(queues[lane])
            if not math.isfinite(n) or not math.isfinite(q) or q < 0 or n < q:
                raise ValueError(f"{lane}: require finite total >= queued >= 0, got {n}, {q}")
            length = self.lanes[lane]["length"]
            storage = max(length / 7.5, 1.0)
            features[lane] = (q / storage, (n - q) / storage, min(1.0, n * 5.0 / length))
        active = self._active_links(iid)
        frame = []
        for a, b in layout["movements"]:
            qa, na, oa = features[a]
            qb, nb, ob = features[b]
            frame.append([float((a, b) in active), qa, qb, na, nb,
                          oa, ob, self._downstream_signal(b)])
        phase_time = float(self.world.id2intersection[iid].current_phase_time)
        if not math.isfinite(phase_time) or phase_time < 0:
            raise ValueError("current_phase_time must be finite and nonnegative")
        self._history[iid].append(frame)
        result = {
            "feature_schema": FEATURE_SCHEMA,
            "states": list(self._history[iid]),
            "movement_static": layout["movement_static"],
            "phase_movements": layout["phase_movements"],
            "phase_mask": mask,
            "topology": layout["topology"],
            "context": [phase_time / 60.0, self.action_interval_seconds / 10.0],
            "phase_ids": layout["phase_ids"],
            "movement_ids": [list(pair) for pair in layout["movements"]],
            "metadata": {
                "adapter": "cityflow_lane_link_v1",
                "state_features": list(STATE_FEATURES),
                "count_scope": "whole_lane_shared_across_turns",
                "occupancy": "proxy_clipped_vehicle_count_times_5m_over_length",
                "length": "full_road_polyline_without_intersection_width_trimming",
                "downstream_signal": "static_downstream_controlled_lane_uncontrolled_zero",
                "storage_spacing_m": 7.5,
                "simulator_time": now,
                "actual_simulator_phase": int(self.world.id2intersection[iid]._current_phase),
                "empty_candidate_phase_ids": [p for p, row in zip(
                    layout["phase_ids"], layout["phase_movements"]) if not any(row)],
            },
        }
        self._last_step[iid], self._last_time[iid] = step, now
        self._cached[iid] = deepcopy(result)
        return deepcopy(result)
