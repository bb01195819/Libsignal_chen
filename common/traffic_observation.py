"""Shared, causal CityFlow observations for the Xuancheng feature experiment."""

from collections import deque
import math

import numpy as np

from common.queue_head_observation import QUEUE_MODES, QueueHeadObservation


PHASE_CHANNELS = 5


def phase_inputs(world, intersection, modes):
    return world.traffic_observation.features(intersection.id, modes).ravel()


class TrafficObservation:
    def __init__(self, world, interval, temporal=False, diagnostics=False, queue_heads=False,
                 phase_diagnostics=False, track_wait_tail=False, event_tracking=False):
        self.world = world
        self.interval = interval
        self.temporal = temporal
        self.diagnostics = diagnostics
        self.phase_diagnostics = phase_diagnostics
        self.event_tracking = event_tracking
        self.track_service = diagnostics or event_tracking
        self.window = round(30 / world.interval)
        self.lanes = tuple(world.all_lanes)
        self.index = {lane: idx for idx, lane in enumerate(self.lanes)}
        self.lane_roads = {lane: lane.rsplit("_", 1)[0] for lane in self.lanes}
        nodes = {node["id"]: node for node in world.roadnet["intersections"]}
        capacity = {}
        for road in world.roadnet["roads"]:
            length = world.get_road_length(road)
            for endpoint in ("startIntersection", "endIntersection"):
                node = nodes[road[endpoint]]
                if not node["virtual"]:
                    length -= node["width"]
            capacity[road["id"]] = max(1, math.floor(length / 7.5))
        self.capacity = np.array(
            [capacity[self.lane_roads[lane]] for lane in self.lanes], dtype=np.float32
        )
        self.phase_rows = {}
        self.green_rows = []
        self.controlled_lanes = set()
        self.links = set()
        starts, ends = [], []
        for inter in world.intersections:
            start = len(starts)
            green = {}
            for phase, pairs in zip(inter.phases, inter.phase_available_lanelinks):
                pairs = set(pairs)
                self.links.update(pairs)
                source_lanes = sorted({self.index[lane] for lane, _ in pairs})
                starts.append(source_lanes)
                ends.append(sorted({self.index[lane] for _, lane in pairs}))
                green[phase] = np.array(source_lanes, dtype=np.intp)
                self.controlled_lanes.update(source_lanes)
            self.phase_rows[inter.id] = slice(start, len(starts))
            self.green_rows.append((inter, green))
        self.starts, self.start_mask = self._padded(starts)
        self.ends, self.end_mask = self._padded(ends)
        if event_tracking:
            self.junction_lanes = {inter.id: np.unique(self.starts[rows][self.start_mask[rows]])
                                   for inter in world.intersections for rows in [self.phase_rows[inter.id]]}
        if phase_diagnostics:
            if not diagnostics or not queue_heads:
                raise ValueError("Phase diagnostics require traffic and queue-head diagnostics")
            self.link_keys = sorted(self.links)
            self.link_indices = {link: i for i, link in enumerate(self.link_keys)}
        self.queue_heads = (
            QueueHeadObservation(world, self.index, self.lane_roads, self.phase_rows, self.capacity,
                                 track_wait_tail=track_wait_tail or phase_diagnostics)
            if queue_heads else None
        )
        self.reset()

    @staticmethod
    def _padded(rows):
        shape = (len(rows), max(1, max(map(len, rows), default=0)))
        indices = np.zeros(shape, dtype=np.intp)
        mask = np.zeros(shape, dtype=bool)
        for i, row in enumerate(rows):
            indices[i, :len(row)] = row
            mask[i, :len(row)] = True
        return indices, mask

    def _vector(self, values):
        return np.fromiter((values.get(lane, 0) for lane in self.lanes), np.float32)

    def reset(self):
        self.tick = 0
        self.last_lane = {}
        self.arrival_history = deque()
        self.queue_history = deque(maxlen=self.window + 1)
        self.arrivals = np.zeros(len(self.lanes), dtype=np.float32)
        self.waiting = self._vector(self.world.eng.get_lane_waiting_vehicle_count())
        self.queue_history.append(self.waiting)
        self.values = np.zeros((len(self.starts), PHASE_CHANNELS), dtype=np.float32)
        if self.queue_heads is not None:
            self.queue_heads.reset()
        self._snapshot()
        if self.event_tracking:
            self.event_by_junction = {}
            self.event_trace = []
        if self.track_service:
            self.green_queued = np.zeros(len(self.lanes), dtype=np.int32)
            self.crossings = np.zeros(len(self.lanes), dtype=np.int32)
            self.queued_red = np.zeros(len(self.lanes), dtype=np.int32)
            self.max_queued_red = self.queued_red.copy()
            self.eligible_intervals = self.queued_red.copy()
            self.low_intervals = self.queued_red.copy()
            self.phase_trace = [self.values.copy()]
            self.waiting_trace = [self.waiting.copy()]
            self.service_trace = []
            if self.queue_heads is not None:
                self.queue_head_trace = [self._queue_head_scores()]
        if self.phase_diagnostics:
            self.requested_phase_trace = []
            self.actual_phase_trace = []
            self.queue_head_space_trace = [self.queue_heads.head_space.copy()]
            self.queue_head_wait_tail_trace = [self.queue_heads.wait_tail.copy()]
            self.link_crossings = np.zeros(len(self.link_keys), dtype=np.int32)
            self.link_crossing_trace = []

    def _queue_head_scores(self):
        return np.stack((self.queue_heads.wait_only, self.queue_heads.wait_with_space), axis=1)

    def record_phases(self, actions):
        if (self.tick - 1) % self.interval == 0:
            legal_ids = []
            for action, inter in zip(actions, self.world.intersections):
                index = int(action)
                if not 0 <= index < len(inter.phases):
                    raise ValueError(f"Illegal candidate phase {index} at {inter.id}")
                legal_ids.append(inter.phases[index])
            self.requested_phase_trace.append(legal_ids)
        self.actual_phase_trace.append([inter._current_phase for inter in self.world.intersections])

    def _snapshot(self):
        if len(self.queue_history) > 1:
            delta = self.waiting - self.queue_history[0]
            self.values[:, 0] = self._phase_mean(self.arrivals / self.capacity)
            self.values[:, 1] = self._phase_mean(delta / self.capacity)
            self.values[:, 2] = (len(self.queue_history) - 1) / self.window
            self.values[~self.start_mask.any(axis=1), :3] = 0
        counts = self._vector(self.world.eng.get_lane_vehicle_count())
        if self.queue_heads is not None:
            self.queue_heads.snapshot(counts)
        space = np.maximum(0, 1 - counts / self.capacity)[self.ends]
        self.values[:, 3] = np.where(self.end_mask, space, 1).min(axis=1)
        self.values[:, 3] *= self.end_mask.any(axis=1)
        self.values[:, 4] = (
            (space * self.end_mask).sum(axis=1) / self.end_mask.sum(axis=1).clip(min=1)
        )

    def _phase_mean(self, vector):
        return (vector[self.starts] * self.start_mask).sum(axis=1) / (
            self.start_mask.sum(axis=1).clip(min=1)
        )

    def step(self):
        self.tick += 1
        if self.queue_heads is not None:
            self.queue_heads.step()
        if self.temporal or self.track_service:
            previous_waiting = self.waiting
            self.waiting = self._vector(self.world.eng.get_lane_waiting_vehicle_count())
            arrivals = np.zeros_like(self.arrivals)
            for lane, vehicles in self.world.dic_lane_vehicle_current_step.items():
                for vehicle in vehicles:
                    previous = self.last_lane.get(vehicle)
                    if previous == lane:
                        continue
                    if previous is None or self.lane_roads[previous] != self.lane_roads[lane]:
                        arrivals[self.index[lane]] += 1
                        if self.track_service and (previous, lane) in self.links:
                            self.crossings[self.index[previous]] += 1
                            if self.phase_diagnostics:
                                self.link_crossings[self.link_indices[previous, lane]] += 1
                    self.last_lane[vehicle] = lane
            # Keep a vehicle's last ordinary lane while it traverses a lane link.
            if self.tick % self.window == 0:
                active = set(self.world.eng.get_vehicles(include_waiting=False))
                self.last_lane = {v: lane for v, lane in self.last_lane.items() if v in active}
            self.arrival_history.append(arrivals)
            self.arrivals += arrivals
            if len(self.arrival_history) > self.window:
                self.arrivals -= self.arrival_history.popleft()
            self.queue_history.append(self.waiting)
            if self.track_service:
                green = np.zeros(len(self.lanes), dtype=bool)
                for inter, phases in self.green_rows:
                    lanes = phases.get(inter._current_phase)
                    if lanes is not None:
                        green[lanes] = True
                queued = (previous_waiting > 0) | (self.waiting > 0)
                self.green_queued += green & queued
                self.queued_red = np.where(queued & ~green, self.queued_red + 1, 0)
                np.maximum(self.max_queued_red, self.queued_red, out=self.max_queued_red)
        if self.tick % self.interval == 0:
            self._snapshot()
            if self.event_tracking:
                zero = (self.green_queued * self.world.interval >= 3) & (self.crossings == 0)
                self.event_by_junction = {j: bool(zero[ix].any()) for j, ix in self.junction_lanes.items()}
                if self.diagnostics:
                    self.event_trace.append(list(self.event_by_junction.values()))
            if self.diagnostics:
                # A decision interval with at least 3 seconds of queued green.
                eligible = self.green_queued * self.world.interval >= 3
                self.eligible_intervals += eligible
                self.low_intervals += eligible & (self.crossings == 0)
                self.phase_trace.append(self.values.copy())
                self.waiting_trace.append(self.waiting.copy())
                self.service_trace.append(np.stack((self.green_queued, self.crossings)))
                if self.queue_heads is not None:
                    self.queue_head_trace.append(self._queue_head_scores())
                if self.phase_diagnostics:
                    self.queue_head_space_trace.append(self.queue_heads.head_space.copy())
                    self.queue_head_wait_tail_trace.append(self.queue_heads.wait_tail.copy())
                    self.link_crossing_trace.append(self.link_crossings.copy())
                    self.link_crossings.fill(0)
            if self.track_service:
                self.green_queued.fill(0)
                self.crossings.fill(0)

    def features(self, intersection_id, modes):
        values = self.values[self.phase_rows[intersection_id]].copy()
        if "recent" not in modes:
            values[:, :3] = 0
        if "space" not in modes:
            values[:, 3:] = 0
        queue_modes = QUEUE_MODES.intersection(modes)
        if queue_modes:
            phase_rows = self.phase_rows[intersection_id]
            if "wait_with_space" in queue_modes:
                values[:, 0] = self.queue_heads.wait_with_space[phase_rows]
            else:
                values[:, 0] = self.queue_heads.wait_only[phase_rows]
            if "wait_plus_space" in queue_modes:
                values[:, 3] = self.queue_heads.head_space[phase_rows]
            elif "wait_plus_tail" in queue_modes:
                values[:, 3] = self.queue_heads.wait_tail[phase_rows]
        return values

    def summary(self):
        lanes = sorted(self.controlled_lanes)
        eligible = int(self.eligible_intervals[lanes].sum())
        low = int(self.low_intervals[lanes].sum())
        result = {
            "queued_green_lane_intervals": eligible,
            "zero_discharge_lane_intervals": low,
            "zero_discharge_fraction": low / eligible if eligible else None,
            "lanes_with_queued_red_over_120s": int(
                (self.max_queued_red[lanes] * self.world.interval > 120).sum()
            ),
            "max_queued_red_seconds": float(
                self.max_queued_red[lanes].max(initial=0) * self.world.interval
            ),
        }
        if self.queue_heads is not None:
            result.update(self.queue_heads.summary())
        if self.phase_diagnostics:
            head_wait = np.asarray(self.queue_head_trace)[:-1, :, 0]
            space = np.asarray(self.queue_head_space_trace)[:-1]
            requested = np.asarray(self.requested_phase_trace)
            urgent = head_wait >= 1
            open_urgent = urgent & (space >= 0.20 - 1e-6)
            full_urgent = urgent & ~open_urgent
            wait_tail = np.asarray(self.queue_head_wait_tail_trace)[:-1]
            conditions = {"open_urgent": open_urgent, "full_urgent": full_urgent,
                          "waiting_at_least_180s": wait_tail >= 0.5}
            result["queue_head_nonzero_phase_samples"] = int(np.count_nonzero(head_wait))
            result["queue_head_wait_tail_phase_samples"] = int(np.count_nonzero(wait_tail))
            counts = dict.fromkeys(conditions, 0)
            opportunities = counts.copy()
            for col, (inter, _) in enumerate(self.green_rows):
                row = self.phase_rows[inter.id]
                selected = requested[:, col, None] == np.asarray(inter.phases)[None, :]
                for label, eligible_phase in conditions.items():
                    counts[label] += int((eligible_phase[:, row] & selected).sum())
                    opportunities[label] += int(eligible_phase[:, row].any(axis=1).sum())
            for label in counts:
                result[f"{label}_phase_opportunities"] = opportunities[label]
                result[f"{label}_phase_requests"] = counts[label]
        return result

    def save_trace(self, path):
        queue_head_fields = {}
        if self.queue_heads is not None:
            queue_head_fields = {
                "queue_head_phase_scores": self.queue_head_trace,
                "queue_head_phase_score_columns": ["wait_only", "wait_with_space"],
            }
        if self.phase_diagnostics:
            queue_head_fields.update({
                "queue_head_receiving_space": self.queue_head_space_trace,
                "queue_head_wait_tail": self.queue_head_wait_tail_trace,
                "requested_phase_id_by_interval": np.asarray(self.requested_phase_trace, dtype=np.int16),
                "actual_phase_id_by_second": np.asarray(self.actual_phase_trace, dtype=np.int16),
                "candidate_phase_ids": [phase for inter in self.world.intersections for phase in inter.phases],
                "crossing_lane_links": np.asarray(self.link_keys),
                "lane_link_crossings_by_interval": np.asarray(self.link_crossing_trace, dtype=np.int32),
            })
        if self.event_tracking:
            queue_head_fields["zero_discharge_tags"] = self.event_trace
        np.savez_compressed(
            path,
            lanes=self.lanes,
            intersections=list(self.phase_rows),
            phase_offsets=[row.start for row in self.phase_rows.values()] + [len(self.starts)],
            phase_input_lanes=self.starts,
            phase_input_mask=self.start_mask,
            phase_output_lanes=self.ends,
            phase_output_mask=self.end_mask,
            phase_features=self.phase_trace,
            waiting=self.waiting_trace,
            interval_green_seconds_and_crossings=self.service_trace,
            **queue_head_fields,
        )
