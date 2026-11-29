"""Track stopped queue heads and score the phases that can serve them."""

from collections import defaultdict

import numpy as np


WAIT_LIMIT_SECONDS = 120
WAIT_TAIL_SECONDS = 120
MIN_RECEIVING_SPACE = 0.20
QUEUE_MODES = frozenset({"wait_only", "wait_with_space", "wait_plus_space", "wait_plus_tail"})


def next_road(route, current):
    """Return the next road only when the current position is unambiguous."""
    roads = route.split() if isinstance(route, str) else ()
    positions = [index for index, road in enumerate(roads) if road == current]
    if len(positions) == 1 and positions[0] + 1 < len(roads):
        return roads[positions[0] + 1]
    return None


class QueueHeadObservation:
    def __init__(self, world, index, lane_roads, phase_rows, capacity, track_wait_tail=False):
        self.world = world
        self.index = index
        self.lane_roads = lane_roads
        self.capacity = capacity
        self.wait_cap = WAIT_LIMIT_SECONDS + (WAIT_TAIL_SECONDS if track_wait_tail else 0)
        self.movements = defaultdict(list)
        for inter in world.intersections:
            offset = phase_rows[inter.id].start
            for index_in_inter, pairs in enumerate(inter.phase_available_lanelinks):
                for source, target in sorted(set(pairs)):
                    self.movements[source].append(
                        (offset + index_in_inter, self.lane_roads[target], self.index[target])
                    )
        self.source_lanes = sorted(self.movements)
        self.phase_count = sum(len(inter.phases) for inter in world.intersections)
        self.reset()

    def reset(self):
        self.waits = {}
        self.wait_only = np.zeros(self.phase_count, dtype=np.float32)
        self.wait_with_space = self.wait_only.copy()
        self.head_space = self.wait_only.copy()
        self.wait_tail = self.wait_only.copy()
        self.head_samples = 0
        self.missing_routes = 0
        self.unmapped_movements = 0
        self.overdue_ready = 0

    def step(self):
        stopped = self.world.eng.get_vehicle_speed()
        self.waits = {
            vehicle: min(self.wait_cap, self.waits.get(vehicle, 0) + self.world.interval)
            for vehicle, speed in stopped.items() if speed <= 0.1
        }

    def snapshot(self, counts):
        self.wait_only.fill(0)
        self.wait_with_space.fill(0)
        self.head_space.fill(0)
        self.wait_tail.fill(0)
        if not self.waits:
            return
        engine = self.world.eng
        distance = engine.get_vehicle_distance()
        space = np.maximum(0, 1 - counts / self.capacity)
        occupants = self.world.dic_lane_vehicle_current_step
        # A tied wait score keeps the first (lexicographically smallest) lane.
        for lane in self.source_lanes:
            movements = self.movements[lane]
            stopped = [v for v in occupants.get(lane) or ()
                       if v in self.waits and v in distance]
            if not stopped:
                continue
            head = max(stopped, key=lambda v: (distance[v], v))
            self.head_samples += 1
            try:
                target = next_road(engine.get_vehicle_info(head).get("route", ""), self.lane_roads[lane])
            except RuntimeError:
                target = None
            if target is None:
                self.missing_routes += 1
                continue
            matching = [(phase, out) for phase, road, out in movements if road == target]
            if not matching:
                self.unmapped_movements += 1
                continue
            stopped_seconds = self.waits[head]
            wait = min(stopped_seconds, WAIT_LIMIT_SECONDS) / WAIT_LIMIT_SECONDS
            tail = np.float32((stopped_seconds - WAIT_LIMIT_SECONDS) / WAIT_TAIL_SECONDS)
            receiving_space = {}
            can_release = False
            for phase, out in matching:
                receiving_space[phase] = max(receiving_space.get(phase, 0.0), space[out])
                if space[out] >= MIN_RECEIVING_SPACE - 1e-6:
                    self.wait_with_space[phase] = max(self.wait_with_space[phase], wait)
                    can_release = True
            for phase, residual in receiving_space.items():
                if np.float32(wait) > self.wait_only[phase]:
                    self.wait_only[phase] = wait
                    self.head_space[phase] = residual
                if tail > self.wait_tail[phase]:
                    self.wait_tail[phase] = tail
            self.overdue_ready += wait >= 1 and can_release

    def summary(self):
        return {
            "queue_head_samples": self.head_samples,
            "queue_head_route_missing": self.missing_routes,
            "queue_head_route_unmapped": self.unmapped_movements,
            "queue_head_route_missing_fraction": (
                self.missing_routes / self.head_samples if self.head_samples else None
            ),
            "queue_head_overdue_releasable_samples": self.overdue_ready,
        }
