"""DQN with a persistent incoming-road saturation penalty.

This intentionally subclasses the repository's DQN implementation so the
network, state, replay buffer, optimiser and learning schedule stay identical.
Only the reward differs.
"""

import math

import numpy as np

from common.registry import Registry
from .dqn import DQNAgent


@Registry.register_model('dqn_spillback')
class DQNSpillbackAgent(DQNAgent):
    """Penalise incoming roads that stay close to their physical capacity."""

    def __init__(self, world, rank):
        super().__init__(world, rank)
        params = Registry.mapping['model_mapping']['setting'].param
        self.full_threshold = float(params.get('spillback_full_threshold', 0.85))
        self.grace_seconds = float(params.get('spillback_grace_seconds', 30.0))
        self.penalty_weight = float(params.get('spillback_penalty_weight', 12.0))
        self.duration_scale = float(params.get('spillback_duration_scale', 60.0))
        self.penalty_cap = float(params.get('spillback_penalty_cap', 10.0))
        self.vehicle_spacing = float(params.get('spillback_vehicle_spacing', 7.5))
        if not 0 < self.full_threshold <= 1:
            raise ValueError('spillback_full_threshold must be in (0, 1]')
        if min(self.duration_scale, self.vehicle_spacing) <= 0:
            raise ValueError('spillback_duration_scale and spillback_vehicle_spacing must be positive')
        self._init_spillback_state()

    def _init_spillback_state(self):
        """Build capacity estimates for this intersection's incoming roads."""
        self.road_full_seconds = {}
        self.road_capacities = {}
        self._last_spillback_update_time = None
        self.last_spillback_penalty = 0.0

        # This variant is deliberately CityFlow-specific. CityFlow keeps road
        # geometry as dictionaries, allowing a capacity estimate from length
        # and lane count. For a SUMO road ID (a string), retain the base reward.
        for road in self.inter.in_roads:
            if not isinstance(road, dict):
                continue
            road_id = road['id']
            lane_count = max(1, len(road.get('lanes', [])))
            length = self.world.get_road_length(road)
            per_lane_capacity = max(1, int(math.floor(length / self.vehicle_spacing)))
            self.road_capacities[road_id] = lane_count * per_lane_capacity
            self.road_full_seconds[road_id] = 0.0

    def reset(self):
        super().reset()
        self._init_spillback_state()

    def _update_spillback_penalty(self):
        """Return a duration-weighted penalty for saturated incoming roads.

        A road counts as full when its current vehicle count reaches the
        configured fraction of estimated physical capacity. Its timer resets
        as soon as it drops below that threshold. The per-road penalty grows
        linearly after a grace period and is capped for numerical stability.
        """
        if not self.road_capacities:
            return 0.0

        now = float(self.world.eng.get_current_time())
        if self._last_spillback_update_time is None:
            elapsed = float(self.world.interval)
        else:
            elapsed = max(0.0, now - self._last_spillback_update_time)
        self._last_spillback_update_time = now

        lane_counts = self.world.get_info('lane_count')
        penalties = []
        for road in self.inter.in_roads:
            if not isinstance(road, dict) or road['id'] not in self.road_capacities:
                continue
            road_id = road['id']
            lane_ids = [f"{road_id}_{index}" for index in range(len(road.get('lanes', [])))]
            occupancy = sum(lane_counts.get(lane_id, 0) for lane_id in lane_ids)
            occupancy_ratio = occupancy / self.road_capacities[road_id]
            if occupancy_ratio >= self.full_threshold:
                self.road_full_seconds[road_id] += elapsed
            else:
                self.road_full_seconds[road_id] = 0.0

            excess_duration = max(0.0, self.road_full_seconds[road_id] - self.grace_seconds)
            duration_factor = min(excess_duration / self.duration_scale, self.penalty_cap)
            penalties.append(self.penalty_weight * duration_factor * occupancy_ratio)

        return float(np.mean(penalties)) if penalties else 0.0

    def get_reward(self):
        base_reward = super().get_reward()
        self.last_spillback_penalty = self._update_spillback_penalty()
        return base_reward - self.last_spillback_penalty
