"""Reward-only per-lane spillback DQN for controlled Xuancheng ablations.

This preserves the lane-capacity calculation and saturation-duration penalty of
``dqn_spillback_guard`` while intentionally retaining the unmodified DQN
observation and action selection.  In particular it has no feeder context,
no movement-red/current-green features, no forced service action and no
minimum-green action hold.
"""
import math

import numpy as np

from common.registry import Registry
from .dqn import DQNAgent


@Registry.register_model('dqn_lane_max_reward')
class DQNLaneMaxRewardAgent(DQNAgent):
    """Original DQN plus only a worst-local-lane spillback reward penalty."""

    def __init__(self, world, rank):
        p = Registry.mapping['model_mapping']['setting'].param
        self.full_threshold = float(p.get('spillback_full_threshold', .85))
        self.release_threshold = float(p.get('spillback_release_threshold', .70))
        self.grace_seconds = float(p.get('spillback_grace_seconds', 30))
        self.duration_scale = float(p.get('spillback_duration_scale', 60))
        self.penalty_weight = float(p.get('spillback_penalty_weight', 12))
        self.penalty_cap = float(p.get('spillback_penalty_cap', 10))
        self.spacing = float(p.get('spillback_vehicle_spacing', 7.5))
        if not 0 < self.release_threshold < self.full_threshold <= 1:
            raise ValueError('Require 0 < release threshold < full threshold <= 1')
        if min(self.duration_scale, self.spacing) <= 0:
            raise ValueError('Spillback duration scale and vehicle spacing must be positive')
        super().__init__(world, rank)
        self._init_lane_state()

    def _init_lane_state(self):
        if not all(isinstance(road, dict) for road in self.inter.in_roads):
            raise ValueError('dqn_lane_max_reward currently supports CityFlow only')
        nodes = {node['id']: node for node in self.world.roadnet['intersections']}

        def effective_length(road):
            points = road['points']
            length = sum(math.hypot(b['x'] - a['x'], b['y'] - a['y'])
                         for a, b in zip(points, points[1:]))
            for endpoint in ('startIntersection', 'endIntersection'):
                node = nodes[road[endpoint]]
                if not node['virtual']:
                    length -= node['width']
            return max(0, length)

        self.local_lanes = []
        capacities = []
        for road in self.inter.in_roads:
            capacity = max(1, math.floor(effective_length(road) / self.spacing))
            for lane_index in range(len(road['lanes'])):
                self.local_lanes.append(f"{road['id']}_{lane_index}")
                capacities.append(capacity)
        self.lane_capacity = np.asarray(capacities, dtype=float)
        self._clear_lane_state()

    def _clear_lane_state(self):
        size = len(self.local_lanes)
        self.full_seconds = np.zeros(size)
        self.saturated = np.zeros(size, dtype=bool)
        self.occupancy = np.zeros(size)
        self._last_time = float(self.world.eng.get_current_time())
        self.last_spillback_penalty = 0.0
        self.max_spillback_penalty = 0.0

    def reset(self):
        super().reset()
        self._clear_lane_state()

    def _update_lane_penalty(self):
        now = float(self.world.eng.get_current_time())
        if now < self._last_time:
            self._clear_lane_state()
        elapsed = max(0.0, now - self._last_time)
        if elapsed == 0:
            return
        self._last_time = now
        lane_count = self.world.get_info('lane_count')
        self.occupancy = np.asarray(
            [lane_count.get(lane, 0) for lane in self.local_lanes], dtype=float
        ) / self.lane_capacity
        self.saturated = ((self.occupancy >= self.full_threshold) |
                          (self.saturated & (self.occupancy >= self.release_threshold)))
        self.full_seconds = np.where(self.saturated, self.full_seconds + elapsed, 0)
        duration = np.maximum(self.full_seconds - self.grace_seconds, 0) / self.duration_scale
        penalties = self.penalty_weight * duration * self.occupancy
        self.last_spillback_penalty = min(
            self.penalty_cap, float(np.max(penalties)) if penalties.size else 0.0
        )
        self.max_spillback_penalty = max(self.max_spillback_penalty,
                                         self.last_spillback_penalty)

    def get_reward(self):
        self._update_lane_penalty()
        return super().get_reward() - self.last_spillback_penalty

    def get_control_diagnostics(self):
        return {
            'variant': type(self).__name__,
            'intersection': self.id,
            'guard_overrides': 0,
            # Required by the shared trainer diagnostic schema.  This
            # reward-only agent deliberately does not track red-time state.
            'max_queued_red_seconds': 0.0,
            'max_spillback_penalty': self.max_spillback_penalty,
            'local_lanes': self.local_lanes,
        }
