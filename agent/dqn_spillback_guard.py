"""CityFlow DQN with per-lane saturation and demand-driven anti-starvation.

The guard selects an existing nonconflicting green phase; World retains its
clearance transitions. This is a constrained DQN, not the original reward-only
experiment. Its observation/action shapes require freshly trained checkpoints.
"""
import math

import numpy as np

from common.registry import Registry
from .dqn import DQNAgent


@Registry.register_model('dqn_spillback_guard')
class DQNSpillbackGuardAgent(DQNAgent):
    def __init__(self, world, rank):
        p = Registry.mapping['model_mapping']['setting'].param
        self.full_threshold = float(p.get('spillback_full_threshold', .85))
        self.release_threshold = float(p.get('spillback_release_threshold', .70))
        self.grace_seconds = float(p.get('spillback_grace_seconds', 30))
        self.duration_scale = float(p.get('spillback_duration_scale', 60))
        self.penalty_weight = float(p.get('spillback_penalty_weight', 12))
        self.penalty_cap = float(p.get('spillback_penalty_cap', 10))
        self.spacing = float(p.get('spillback_vehicle_spacing', 7.5))
        self.max_red = float(p.get('guard_max_red_seconds', 120))
        self.min_green = float(p.get('guard_min_green_seconds', 10))
        self.context_max_road_length = float(
            p.get('guard_upstream_context_max_road_length', 120)
        )
        if not 0 < self.release_threshold < self.full_threshold <= 1:
            raise ValueError('Require 0 < release threshold < full threshold <= 1')
        if min(self.duration_scale, self.spacing, self.max_red,
               self.min_green, self.context_max_road_length) <= 0:
            raise ValueError('Guard durations and spacing must be positive')
        super().__init__(world, rank)
        self._clear_guard_state()

    def _build_model(self):
        # Called by DQN.__init__ before it creates its optimizer, and on load.
        if not hasattr(self, '_base_input_length'):
            self._init_topology()
            self._base_input_length = self.ob_length
            self.ob_length += 2 * len(self.guard_lanes) + len(self.link_lanes) + 1
        return super()._build_model()

    def _init_topology(self):
        if not all(isinstance(r, dict) for r in self.inter.in_roads):
            raise ValueError('dqn_spillback_guard currently supports CityFlow only')
        nodes = {i['id']: i for i in self.world.roadnet['intersections']}
        roads = {r['id']: r for r in self.world.roadnet['roads']}
        raw = nodes[self.inter.id]
        self.guard_lanes, capacities = [], []
        self.local_guard_lanes = []
        context_by_start_road = {}

        def effective_length(road):
            points = road['points']
            length = sum(math.hypot(b['x'] - a['x'], b['y'] - a['y'])
                         for a, b in zip(points, points[1:]))
            for key in ('startIntersection', 'endIntersection'):
                node = nodes[road[key]]
                if not node['virtual']:
                    length -= node['width']
            return max(0, length)

        def append_lane(lane, capacity):
            if lane not in self.guard_lanes:
                self.guard_lanes.append(lane)
                capacities.append(capacity)

        for road in self.inter.in_roads:
            length = effective_length(road)
            capacity = max(1, math.floor(length / self.spacing))
            for idx in range(len(road['lanes'])):
                lane = f"{road['id']}_{idx}"
                self.local_guard_lanes.append(lane)
                append_lane(lane, capacity)

            # A short incoming road can fill and push its queue behind the
            # upstream junction. Include only feeder lanes whose laneLinks
            # actually enter this road, rather than every lane at that node.
            feeder_lanes = set()
            if length <= self.context_max_road_length:
                upstream = nodes[road['startIntersection']]
                for link in upstream.get('roadLinks', []):
                    if link['endRoad'] != road['id']:
                        continue
                    feeder = roads[link['startRoad']]
                    for lane_link in link.get('laneLinks', []):
                        feeder_lanes.add(
                            f"{feeder['id']}_{lane_link['startLaneIndex']}"
                        )
                for lane in sorted(feeder_lanes):
                    feeder_id = lane.rsplit('_', 1)[0]
                    feeder_capacity = max(
                        1, math.floor(effective_length(roads[feeder_id]) / self.spacing)
                    )
                    append_lane(lane, feeder_capacity)
            context_by_start_road[road['id']] = tuple(sorted(feeder_lanes))

        local_set = set(self.local_guard_lanes)
        self.context_lanes = [lane for lane in self.guard_lanes if lane not in local_set]
        self.local_guard_mask = np.asarray(
            [lane in local_set for lane in self.guard_lanes], dtype=bool
        )
        self.lane_capacity = np.asarray(capacities, dtype=float)
        self.phase_links = [set(links) for links in self.inter.phase_available_roadlinks]
        selectable = sorted(set().union(*self.phase_links))
        self.roadlink_ids = selectable
        self.link_lanes = [
            tuple(sorted({a for a, _ in self.inter.lanelinks_of_roadlink[k]}))
            for k in selectable
        ]
        self.link_demand_lanes = [
            tuple(sorted(set(self.link_lanes[pos]) |
                         set(context_by_start_road.get(self.inter.roadlinks[k][0], ()))))
            for pos, k in enumerate(selectable)
        ]
        self.link_actions = [
            [a for a, links in enumerate(self.phase_links) if k in links]
            for k in selectable
        ]
        if any(not lanes for lanes in self.link_lanes) or any(not a for a in self.link_actions):
            raise ValueError(f'{self.id}: selectable roadLinks need lanes and green phases')

    def _clear_guard_state(self):
        self.full_seconds = np.zeros(len(self.guard_lanes))
        self.saturated = np.zeros(len(self.guard_lanes), dtype=bool)
        self.occupancy = np.zeros(len(self.guard_lanes))
        self.red_seconds = np.zeros(len(self.link_lanes))
        self.max_red_observed = np.zeros(len(self.link_lanes))
        self.green_seconds = np.zeros(len(self.link_lanes))
        self.demand = np.zeros(len(self.link_lanes))
        self._last_time = float(self.world.eng.get_current_time())
        self._last_actual_phase = self.inter._current_phase
        self._green_elapsed = 0.0
        self._decision_time = None
        self._decision = None
        self.guard_overrides = 0
        self.last_spillback_penalty = 0.0
        self.max_spillback_penalty = 0.0

    def reset(self):
        # Base DQN validates only its original generator/phase dimensions.
        augmented_length = self.ob_length
        self.ob_length = self._base_input_length
        try:
            super().reset()
        finally:
            self.ob_length = augmented_length
        self._clear_guard_state()

    def _update_guard_state(self):
        now = float(self.world.eng.get_current_time())
        if now < self._last_time:
            self._clear_guard_state()
        elapsed = max(0.0, now - self._last_time)
        if elapsed == 0:
            return
        self._last_time = now
        counts = self.world.get_info('lane_count')
        waiting = self.world.get_info('lane_waiting_count')
        self.occupancy = np.array([counts.get(lane, 0) for lane in self.guard_lanes]) / self.lane_capacity
        self.saturated = ((self.occupancy >= self.full_threshold) |
                          (self.saturated & (self.occupancy >= self.release_threshold)))
        self.full_seconds = np.where(self.saturated, self.full_seconds + elapsed, 0)
        # Conservative potential movement demand: a queued start lane may
        # contain vehicles for any of its turns. We do not infer their routes.
        self.demand = np.array([sum(waiting.get(lane, 0) for lane in lanes)
                                for lanes in self.link_demand_lanes])
        actual = self.inter._current_phase
        if actual in self.inter.yellow_phase_id:
            served = set()
            self._green_elapsed = 0.0
        else:
            served = self.phase_links[self.inter.phases.index(actual)]
            self._green_elapsed = (self._green_elapsed + elapsed
                                   if actual == self._last_actual_phase else elapsed)
        self._last_actual_phase = actual
        for k, roadlink_id in enumerate(self.roadlink_ids):
            if roadlink_id in served:
                self.green_seconds[k] += elapsed
            self.red_seconds[k] = (self.red_seconds[k] + elapsed
                                   if self.demand[k] > 0 and roadlink_id not in served else 0)
        self.max_red_observed = np.maximum(self.max_red_observed, self.red_seconds)
        duration = (np.maximum(self.full_seconds - self.grace_seconds, 0)
                    / self.duration_scale)
        # Reward ownership stays local: upstream feeder lanes are observation
        # context only and must not enlarge this intersection's reward scope.
        local_penalties = (
            self.penalty_weight * duration[self.local_guard_mask]
            * self.occupancy[self.local_guard_mask]
        )
        # One full lane must be sufficient to trigger the penalty. Taking the
        # maximum avoids dilution by empty sibling lanes, while the final cap
        # keeps reward magnitude independent of intersection size.
        self.last_spillback_penalty = min(
            self.penalty_cap,
            float(np.max(local_penalties)) if local_penalties.size else 0.0,
        )
        self.max_spillback_penalty = max(self.max_spillback_penalty, self.last_spillback_penalty)

    def get_ob(self):
        self._update_guard_state()
        extra = np.concatenate((np.minimum(self.occupancy, 2),
                                np.minimum(self.full_seconds / self.duration_scale, self.penalty_cap),
                                np.minimum(self.red_seconds / self.max_red, 10),
                                [min(self._green_elapsed / self.min_green, 2)]))
        return np.concatenate((super().get_ob(), extra[None, :]), axis=1).astype(np.float32)

    def get_reward(self):
        self._update_guard_state()
        return super().get_reward() - self.last_spillback_penalty

    def _guard_action(self, proposed):
        self._update_guard_state()
        now = float(self.world.eng.get_current_time())
        if self._decision_time == now:
            return np.array([self._decision])
        action = int(np.asarray(proposed).reshape(-1)[0])
        original = action
        if self.inter._current_phase in self.inter.yellow_phase_id:
            action = self.inter.action_before_yellow
            if action is None:
                action = self.inter.current_phase
        elif self._green_elapsed < self.min_green:
            action = self.inter.current_phase
        elif np.any(self.red_seconds >= self.max_red):
            oldest = int(np.argmax(self.red_seconds))
            candidates = self.link_actions[oldest]
            if action not in candidates:
                action = max(candidates, key=lambda a: (
                    sum(self.red_seconds[k] for k, roadlink_id in enumerate(self.roadlink_ids)
                        if roadlink_id in self.phase_links[a]),
                    sum(self.demand[k] for k, roadlink_id in enumerate(self.roadlink_ids)
                        if roadlink_id in self.phase_links[a]), -a))
        if action != original:
            self.guard_overrides += 1
        self._decision_time, self._decision = now, int(action)
        return np.array([int(action)])

    def sample(self):
        return self._guard_action(super().sample())

    def get_action(self, ob, phase, test=False):
        return self._guard_action(super().get_action(ob, phase, test=test))

    def get_control_diagnostics(self):
        return {
            'intersection': self.id, 'guard_overrides': self.guard_overrides,
            'max_queued_red_seconds': (
                float(np.max(self.max_red_observed)) if self.max_red_observed.size else 0.0
            ),
            'max_spillback_penalty': self.max_spillback_penalty,
            'upstream_context_lanes': self.context_lanes,
            'movements': [
                {'roadlink': roadlink_id,
                 'from': self.inter.roadlinks[roadlink_id][0],
                 'to': self.inter.roadlinks[roadlink_id][1],
                 'max_queued_red_seconds': float(self.max_red_observed[k]),
                 'green_seconds': float(self.green_seconds[k])}
                for k, roadlink_id in enumerate(self.roadlink_ids)
            ],
            'nonselectable_roadlinks': sorted(
                set(range(len(self.inter.roadlinks))) - set(self.roadlink_ids)
            ),
        }
