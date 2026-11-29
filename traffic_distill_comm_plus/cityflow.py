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

from . import BASE_FEATURE_SCHEMA, FEATURE_SCHEMA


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
            "feature_schema": BASE_FEATURE_SCHEMA,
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


EDGE_FEATURES = (
    "source_release_fraction", "target_drain_fraction",
    "joint_release_and_drain_fraction", "shared_lane_length_over_100m",
    "shared_lane_speed_over_15mps", "shared_lane_count_over_10",
    "shared_lane_occupancy_proxy", "shared_lane_queue_storage_ratio",
)


class CommunicationAdapter(CityFlowMovementAdapter):
    """Capture a synchronous network graph for phase-level communication.

    Edges connect source and target candidate phases through physical lanes on
    directed roads. Both incoming and outgoing attention use this same relation.
    A phase pair is relevant when either source releases or destination drains
    the shared lanes. An all-red receiving phase can consequently represent
    blockage instead of disappearing from the model's message context.
    Operational legality is supplied separately by node phase masks; edge
    geometry never uses teacher labels or future actions.
    """

    def __init__(self, world, history_length=4, action_interval_seconds=10.0):
        super().__init__(world, history_length, action_interval_seconds)
        self.intersection_ids = [
            iid for iid in self.layouts if not self.nodes[iid].get("virtual", False)
        ]
        if not self.intersection_ids:
            raise ValueError("Communication graph needs at least one controlled intersection")
        self._edge_specs = self._build_edge_specs()

    def reset(self):
        super().reset()
        self._network_step = None
        self._network_time = None
        self._network_phases = None
        self._network_cached = None

    def _build_edge_specs(self):
        ids = {iid: i for i, iid in enumerate(self.intersection_ids)}
        shared_by_pair = {}
        outgoing = {
            iid: {b for _, b in self.layouts[iid]["movements"]} for iid in ids
        }
        incoming = {
            iid: {a for a, _ in self.layouts[iid]["movements"]} for iid in ids
        }
        for road_id, road in self.roads.items():
            source, target = road["startIntersection"], road["endIntersection"]
            if source not in ids or target not in ids or source == target:
                continue
            lanes = {f"{road_id}_{i}" for i in range(len(road["lanes"]))}
            shared = lanes & outgoing[source] & incoming[target]
            if shared:
                shared_by_pair.setdefault((source, target), set()).update(shared)
        result = []
        for (source, target), shared in shared_by_pair.items():
            lanes = sorted(shared)
            count = len(lanes)
            physical = [
                sum(self.lanes[lane]["length"] for lane in lanes) / count / 100.0,
                sum(self.lanes[lane]["speed"] for lane in lanes) / count / 15.0,
                count / 10.0,
            ]
            source_layout, target_layout = self.layouts[source], self.layouts[target]
            for p, source_mask in enumerate(source_layout["phase_movements"]):
                release = {
                    movement[1]
                    for movement, active in zip(source_layout["movements"], source_mask)
                    if active and movement[1] in shared
                }
                for q, target_mask in enumerate(target_layout["phase_movements"]):
                    drain = {
                        movement[0]
                        for movement, active in zip(target_layout["movements"], target_mask)
                        if active and movement[0] in shared
                    }
                    if not release and not drain:
                        continue
                    result.append({
                        "source": ids[source], "target": ids[target],
                        "source_phase": p, "target_phase": q,
                        "features": [
                            len(release) / count, len(drain) / count,
                            len(release & drain) / count,
                        ] + physical,
                        "lanes": lanes,
                    })
        return result

    def _phase_state(self):
        return {
            iid: (int(inter._current_phase), float(inter.current_phase_time))
            for iid, inter in self.world.id2intersection.items()
        }

    def observe_network(self, step, phase_masks=None):
        """Return one same-instant graph, cached once per decision step.

        Repeated calls may update operational masks without appending history.
        Changed time/phase at the same step is rejected. Reset this adapter
        after every simulator episode reset, including when time stays zero.
        Supplied masks must name exactly all controlled graph intersections.
        """
        if isinstance(step, bool) or not isinstance(step, Integral) or step < 0:
            raise ValueError("step must be a nonnegative integer")
        step = int(step)
        masks = {}
        if phase_masks is not None:
            if set(phase_masks) != set(self.intersection_ids):
                raise ValueError("phase_masks must cover exactly all controlled graph intersections")
            for iid in self.intersection_ids:
                mask = list(phase_masks[iid])
                if (len(mask) != len(self.layouts[iid]["phase_ids"]) or
                        any(not isinstance(x, (bool, np.bool_)) for x in mask) or
                        not any(mask)):
                    raise ValueError(f"{iid}: phase mask needs a boolean per phase and one legal action")
                masks[iid] = [bool(x) for x in mask]
        else:
            masks = {iid: [True] * len(self.layouts[iid]["phase_ids"])
                     for iid in self.intersection_ids}
        now, phases = self._time(), self._phase_state()
        if self._network_step is not None and step < self._network_step:
            raise ValueError("Decision step went backwards: call adapter.reset() at episode start")
        if step == self._network_step:
            if now != self._network_time or phases != self._network_phases:
                raise ValueError("Same decision step requested after simulator time/phase changed")
            result = deepcopy(self._network_cached)
            for node in result["nodes"]:
                node["phase_mask"] = masks[node["intersection_id"]]
            return result
        counts = self.world.eng.get_lane_vehicle_count()
        queues = self.world.eng.get_lane_waiting_vehicle_count()
        observations = []
        for iid in self.intersection_ids:
            observation = self.observe(
                iid, step, lane_count=counts, lane_waiting_count=queues,
                phase_mask=masks[iid],
            )
            if observation["metadata"]["actual_simulator_phase"] != phases[iid][0]:
                raise ValueError("Cached node phase changed before network capture")
            observation["intersection_id"] = iid
            observations.append(observation)
        edges = []
        for spec in self._edge_specs:
            occupancy, queue_ratio = [], []
            for lane in spec["lanes"]:
                if lane not in counts or lane not in queues:
                    raise ValueError(f"Missing shared-lane measurements for {lane}")
                count, queue = float(counts[lane]), float(queues[lane])
                if (not math.isfinite(count) or not math.isfinite(queue) or
                        queue < 0 or count < queue):
                    raise ValueError(f"{lane}: require finite total >= queued >= 0")
                length = self.lanes[lane]["length"]
                occupancy.append(min(1.0, count * 5.0 / length))
                queue_ratio.append(queue / max(length / 7.5, 1.0))
            edge = deepcopy(spec)
            edge["features"] += [
                sum(occupancy) / len(occupancy), sum(queue_ratio) / len(queue_ratio)
            ]
            edges.append(edge)
        if self._time() != now or self._phase_state() != phases:
            raise RuntimeError("Simulator time/phase changed while capturing network state")
        result = {
            "feature_schema": FEATURE_SCHEMA,
            "nodes": observations,
            "edges": edges,
            "step": step,
            "metadata": {
                "adapter": "cityflow_phase_communication_v1",
                "simulator_time": now,
                "edge_features": list(EDGE_FEATURES),
                "edge_direction": "physical_road_source_to_target",
                "phase_pair_rule": "source_releases_or_target_drains_shared_lane",
                "shared_lanes": "source_outgoing_and_target_incoming_lane_links",
                "neighbor_phase_information": "candidate_semantics_and_observed_current_state",
            },
        }
        self._network_step, self._network_time = step, now
        self._network_phases = phases
        self._network_cached = deepcopy(result)
        return result
