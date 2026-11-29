"""Independent DQN congestion interventions for controlled experiments.

Each registered agent changes exactly one part of the base DQN: reward,
observation, or action post-processing.  This deliberately avoids the bundled
``dqn_spillback_guard`` experiment, whose result cannot identify which change
caused an improvement.
"""
import math
import weakref

import numpy as np

from common.registry import Registry
from .dqn import DQNAgent


_CROSSING_CACHE = weakref.WeakKeyDictionary()


def _world_road_crossings(world):
    """Count observed road-to-road transitions once per world/episode state."""
    trajectories = getattr(world, 'vehicle_trajectory', {})
    stamp = (float(world.eng.get_current_time()), id(trajectories))
    cached = _CROSSING_CACHE.get(world)
    if cached is not None and cached[0] == stamp:
        return cached[1]
    crossings = {}
    for trajectory in trajectories.values():
        roads = []
        for item in trajectory:
            lane = item[0]
            if not isinstance(lane, str) or '_' not in lane:
                continue
            road = lane.rsplit('_', 1)[0]
            if not roads or roads[-1] != road:
                roads.append(road)
        for pair in zip(roads, roads[1:]):
            crossings[pair] = crossings.get(pair, 0) + 1
    _CROSSING_CACHE[world] = (stamp, crossings)
    return crossings


class _CongestionVariant(DQNAgent):
    reward_mode = None
    augment_observation = False
    control_mode = None

    def __init__(self, world, rank):
        p = Registry.mapping['model_mapping']['setting'].param
        self.full_threshold = float(p.get('lane_full_threshold', .85))
        self.release_threshold = float(p.get('lane_release_threshold', .70))
        self.queue_threshold = float(p.get('lane_queue_threshold', 10))
        self.grace_seconds = float(p.get('lane_grace_seconds', 30))
        self.duration_scale = float(p.get('lane_duration_scale', 60))
        self.penalty_weight = float(p.get('lane_penalty_weight', 4))
        self.penalty_cap = float(p.get('lane_penalty_cap', 10))
        self.spacing = float(p.get('lane_vehicle_spacing', 7.5))
        self.max_red = float(p.get('guard_max_red_seconds', 120))
        self.min_green = float(p.get('guard_min_green_seconds', 10))
        self.max_clear = float(p.get('guard_max_clear_seconds', 30))
        self.downstream_full = float(p.get('downstream_full_threshold', .85))
        self.context_length = float(p.get('upstream_context_max_road_length', 120))
        if not 0 < self.release_threshold < self.full_threshold <= 1:
            raise ValueError('Require 0 < release threshold < full threshold <= 1')
        if min(self.queue_threshold, self.duration_scale, self.spacing,
               self.max_red, self.min_green, self.max_clear) <= 0:
            raise ValueError('Congestion thresholds and durations must be positive')
        super().__init__(world, rank)
        self._clear_control_state()

    def _build_model(self):
        # DQNAgent calls this polymorphically while constructing its networks.
        if not hasattr(self, '_congestion_topology_ready'):
            self._init_congestion_topology()
            self._congestion_topology_ready = True
        if self.augment_observation and not hasattr(self, '_base_input_length'):
            self._base_input_length = self.ob_length
            self.ob_length += (2 * len(self.local_lanes) + len(self.feeder_lanes)
                               + 2 * len(self.movement_ids))
        return super()._build_model()

    @staticmethod
    def _road_length(road):
        return sum(math.hypot(b['x'] - a['x'], b['y'] - a['y'])
                   for a, b in zip(road['points'], road['points'][1:]))

    def _init_congestion_topology(self):
        if not all(isinstance(r, dict) for r in self.inter.in_roads):
            raise ValueError(f'{type(self).__name__} currently supports CityFlow only')
        nodes = {node['id']: node for node in self.world.roadnet['intersections']}
        roads = {road['id']: road for road in self.world.roadnet['roads']}

        self.local_lanes, self.feeder_lanes = [], []
        self.lane_capacity = {}
        for road in self.inter.in_roads:
            capacity = max(1, math.floor(self._road_length(road) / self.spacing))
            for index in range(len(road['lanes'])):
                lane = f"{road['id']}_{index}"
                self.local_lanes.append(lane)
                self.lane_capacity[lane] = capacity
            if self._road_length(road) <= self.context_length:
                upstream = nodes[road['startIntersection']]
                for link in upstream.get('roadLinks', []):
                    if link['endRoad'] != road['id']:
                        continue
                    feeder = roads[link['startRoad']]
                    feeder_capacity = max(
                        1, math.floor(self._road_length(feeder) / self.spacing)
                    )
                    for lane_link in link.get('laneLinks', []):
                        lane = f"{feeder['id']}_{lane_link['startLaneIndex']}"
                        if lane not in self.local_lanes and lane not in self.feeder_lanes:
                            self.feeder_lanes.append(lane)
                            self.lane_capacity[lane] = feeder_capacity

        self.phase_links = [set(items) for items in self.inter.phase_available_roadlinks]
        self.movement_ids = sorted(set().union(*self.phase_links))
        self.movement_in_lanes, self.movement_out_lanes = [], []
        self.movement_actions = []
        self.pair_to_movement = {}
        for movement in self.movement_ids:
            links = self.inter.lanelinks_of_roadlink[movement]
            self.movement_in_lanes.append(tuple(sorted({a for a, _ in links})))
            self.movement_out_lanes.append(tuple(sorted({b for _, b in links})))
            self.movement_actions.append(
                [action for action, phase in enumerate(self.phase_links) if movement in phase]
            )
            self.pair_to_movement[self.inter.roadlinks[movement]] = len(self.movement_in_lanes) - 1

        self.out_lanes = sorted(set().union(*map(set, self.movement_out_lanes)))
        for lane in self.out_lanes:
            road_id = lane.rsplit('_', 1)[0]
            self.lane_capacity[lane] = max(
                1, math.floor(self._road_length(roads[road_id]) / self.spacing)
            )
        self.lane_actions = {lane: set() for lane in self.local_lanes}
        for pos, lanes in enumerate(self.movement_in_lanes):
            for lane in lanes:
                if lane in self.lane_actions:
                    self.lane_actions[lane].update(self.movement_actions[pos])

    def _clear_control_state(self):
        self._last_time = float(self.world.eng.get_current_time())
        self._last_actual_phase = self.inter._current_phase
        self._decision_time = None
        self._decision = None
        self._clear_action = None
        self._clear_until = 0.0
        self._green_elapsed = 0.0
        self.local_occupancy = np.zeros(len(self.local_lanes))
        self.local_queue = np.zeros(len(self.local_lanes))
        self.local_full = np.zeros(len(self.local_lanes), dtype=bool)
        self.local_full_seconds = np.zeros(len(self.local_lanes))
        self.local_queue_seconds = np.zeros(len(self.local_lanes))
        self.feeder_queue = np.zeros(len(self.feeder_lanes))
        self.feeder_queue_seconds = np.zeros(len(self.feeder_lanes))
        self.movement_demand = np.zeros(len(self.movement_ids))
        self.movement_red = np.zeros(len(self.movement_ids))
        self.max_movement_red = np.zeros(len(self.movement_ids))
        self.movement_green = np.zeros(len(self.movement_ids))
        self.downstream_occupancy = np.zeros(len(self.movement_ids))
        self.last_penalty = 0.0
        self.max_penalty = 0.0
        self.guard_overrides = 0
        self.route_demand_fallbacks = 0

    def reset(self):
        if self.augment_observation:
            augmented = self.ob_length
            self.ob_length = self._base_input_length
            try:
                super().reset()
            finally:
                self.ob_length = augmented
        else:
            super().reset()
        self._clear_control_state()

    def _update_control_state(self):
        now = float(self.world.eng.get_current_time())
        if now < self._last_time:
            self._clear_control_state()
        elapsed = max(0.0, now - self._last_time)
        if elapsed == 0:
            return
        self._last_time = now
        counts = self.world.get_info('lane_count')
        waiting = self.world.get_info('lane_waiting_count')
        self._waiting_counts = waiting
        self.local_occupancy = np.asarray([
            counts.get(lane, 0) / self.lane_capacity[lane] for lane in self.local_lanes
        ], dtype=float)
        self.local_queue = np.asarray([
            waiting.get(lane, 0) for lane in self.local_lanes
        ], dtype=float)
        self.feeder_queue = np.asarray([
            waiting.get(lane, 0) for lane in self.feeder_lanes
        ], dtype=float)
        self.feeder_queue_seconds = np.where(
            self.feeder_queue >= self.queue_threshold,
            self.feeder_queue_seconds + elapsed, 0
        )
        self.local_full = ((self.local_occupancy >= self.full_threshold) |
                           (self.local_full &
                            (self.local_occupancy >= self.release_threshold)))
        self.local_full_seconds = np.where(
            self.local_full, self.local_full_seconds + elapsed, 0
        )
        self.local_queue_seconds = np.where(
            self.local_queue >= self.queue_threshold,
            self.local_queue_seconds + elapsed, 0
        )
        self.movement_demand = np.asarray([
            sum(waiting.get(lane, 0) for lane in lanes)
            for lanes in self.movement_in_lanes
        ], dtype=float)
        self.downstream_occupancy = np.asarray([
            max((counts.get(lane, 0) / self.lane_capacity[lane] for lane in lanes),
                default=0.0)
            for lanes in self.movement_out_lanes
        ], dtype=float)

        actual = self.inter._current_phase
        if actual in self.inter.yellow_phase_id:
            served = set()
            self._green_elapsed = 0.0
        else:
            served = self.phase_links[self.inter.phases.index(actual)]
            self._green_elapsed = (self._green_elapsed + elapsed
                                   if actual == self._last_actual_phase else elapsed)
        self._last_actual_phase = actual
        for pos, movement in enumerate(self.movement_ids):
            if movement in served:
                self.movement_green[pos] += elapsed
            self.movement_red[pos] = (
                self.movement_red[pos] + elapsed
                if self.movement_demand[pos] > 0 and movement not in served else 0
            )
        self.max_movement_red = np.maximum(self.max_movement_red, self.movement_red)

        duration = np.maximum(self.local_full_seconds - self.grace_seconds, 0)
        occupancy_penalties = (self.penalty_weight * duration / self.duration_scale
                               * self.local_occupancy)
        queue_duration = np.maximum(self.local_queue_seconds - self.grace_seconds, 0)
        queue_penalties = (self.penalty_weight * queue_duration / self.duration_scale
                           * self.local_queue / self.queue_threshold)
        feeder_duration = np.maximum(self.feeder_queue_seconds - self.grace_seconds, 0)
        feeder_penalties = (self.penalty_weight * feeder_duration / self.duration_scale
                            * self.feeder_queue / self.queue_threshold)
        if self.reward_mode == 'occupancy':
            raw = float(np.max(occupancy_penalties)) if occupancy_penalties.size else 0.0
        elif self.reward_mode == 'queue':
            raw = float(np.max(queue_penalties)) if queue_penalties.size else 0.0
        elif self.reward_mode == 'upstream_queue':
            raw = float(np.max(feeder_penalties)) if feeder_penalties.size else 0.0
        else:
            raw = 0.0
        self.last_penalty = min(self.penalty_cap, raw)
        self.max_penalty = max(self.max_penalty, self.last_penalty)

    def _route_aware_demand(self):
        """Return exact next-road demand when CityFlow exposes route metadata.

        Missing/non-running vehicle information falls back to the conservative
        lane-level demand for only the affected movements.
        """
        lane_vehicles = self.world.get_info('lane_vehicles')
        exact = np.zeros(len(self.movement_ids))
        fallback_lanes = set()
        for lane in sorted(set().union(*map(set, self.movement_in_lanes))):
            current_road = lane.rsplit('_', 1)[0]
            parsed_waiting = 0
            for vehicle in lane_vehicles.get(lane, []):
                try:
                    info = self.world.eng.get_vehicle_info(vehicle)
                    if info.get('running', 'true').lower() in ('false', '0'):
                        continue
                    if float(info.get('speed', 0)) > .1:
                        continue
                    route = info.get('route', '').split()
                    position = route.index(current_road)
                    next_road = route[position + 1]
                    movement = self.pair_to_movement.get((current_road, next_road))
                    if movement is None:
                        fallback_lanes.add(lane)
                    else:
                        exact[movement] += 1
                        parsed_waiting += 1
                except (KeyError, ValueError, IndexError, RuntimeError):
                    fallback_lanes.add(lane)
            if self._waiting_counts.get(lane, 0) > parsed_waiting:
                fallback_lanes.add(lane)
        if fallback_lanes:
            self.route_demand_fallbacks += 1
            for pos, lanes in enumerate(self.movement_in_lanes):
                if set(lanes) & fallback_lanes:
                    exact[pos] = max(exact[pos], self.movement_demand[pos])
        return exact

    def get_reward(self):
        self._update_control_state()
        return super().get_reward() - self.last_penalty

    def _observation_features(self):
        return np.concatenate((
            np.minimum(self.local_occupancy, 2),
            np.minimum(self.local_full_seconds / self.duration_scale, 10),
            np.minimum(self.feeder_queue / self.queue_threshold, 10),
            np.minimum(self.movement_red / self.max_red, 10),
            np.minimum(self.downstream_occupancy, 2),
        )).astype(np.float32)

    def get_ob(self):
        self._update_control_state()
        base = super().get_ob()
        if not self.augment_observation:
            return base
        return np.concatenate((base, self._observation_features()[None, :]), axis=1)

    def _best_action(self, candidates, demand=None):
        demand = self.movement_demand if demand is None else demand
        return max(candidates, key=lambda action: (
            sum(self.movement_red[pos] for pos, movement in enumerate(self.movement_ids)
                if movement in self.phase_links[action]),
            sum(demand[pos] * max(0, 1 - self.downstream_occupancy[pos])
                for pos, movement in enumerate(self.movement_ids)
                if movement in self.phase_links[action]),
            -action,
        ))

    def _control_action(self, proposed):
        self._update_control_state()
        now = float(self.world.eng.get_current_time())
        if self._decision_time == now:
            return np.asarray([self._decision])
        action = int(np.asarray(proposed).reshape(-1)[0])
        original = action
        if self.control_mode is None:
            return np.asarray([action])
        if self.inter._current_phase in self.inter.yellow_phase_id:
            action = (self.inter.action_before_yellow
                      if self.inter.action_before_yellow is not None
                      else self.inter.current_phase)
        elif self._green_elapsed < self.min_green:
            action = self.inter.current_phase
        elif self.control_mode == 'max_red' and np.any(self.movement_red >= self.max_red):
            exact = self._route_aware_demand()
            overdue = np.where((self.movement_red >= self.max_red) & (exact > 0))[0]
            if overdue.size:
                oldest = int(overdue[np.argmax(self.movement_red[overdue])])
                action = self._best_action(self.movement_actions[oldest], exact)
        elif self.control_mode == 'queue_clear':
            if self._clear_action is not None and now < self._clear_until:
                action = self._clear_action
            else:
                overdue = np.where(self.local_queue_seconds >= self.grace_seconds)[0]
                if overdue.size:
                    lane_pos = int(overdue[np.argmax(self.local_queue_seconds[overdue])])
                    candidates = sorted(self.lane_actions[self.local_lanes[lane_pos]])
                    if candidates:
                        action = self._best_action(candidates, self._route_aware_demand())
                        self._clear_action = action
                        self._clear_until = now + self.max_clear
                else:
                    self._clear_action = None
        elif self.control_mode == 'downstream':
            def risk(candidate):
                positions = [pos for pos, movement in enumerate(self.movement_ids)
                             if movement in self.phase_links[candidate]
                             and self.movement_demand[pos] > 0]
                return max((self.downstream_occupancy[pos] for pos in positions), default=0)
            if risk(action) >= self.downstream_full:
                safe = [candidate for candidate in range(len(self.phase_links))
                        if risk(candidate) < self.downstream_full
                        and any(self.movement_demand[pos] > 0
                                for pos, movement in enumerate(self.movement_ids)
                                if movement in self.phase_links[candidate])]
                if safe:
                    action = self._best_action(safe)
        if action != original:
            self.guard_overrides += 1
        self._decision_time, self._decision = now, int(action)
        return np.asarray([int(action)])

    def sample(self):
        return self._control_action(super().sample())

    def get_action(self, ob, phase, test=False):
        return self._control_action(super().get_action(ob, phase, test=test))

    def get_control_diagnostics(self):
        crossings = _world_road_crossings(self.world)
        return {
            'variant': type(self).__name__,
            'intersection': self.id,
            'guard_overrides': self.guard_overrides,
            'max_queued_red_seconds': float(np.max(self.max_movement_red))
                if self.max_movement_red.size else 0.0,
            'max_spillback_penalty': self.max_penalty,
            'route_demand_fallbacks': self.route_demand_fallbacks,
            'movements': [
                {'roadlink': movement,
                 'from': self.inter.roadlinks[movement][0],
                 'to': self.inter.roadlinks[movement][1],
                 'actual_vehicle_crossings': crossings.get(
                     self.inter.roadlinks[movement], 0
                 ),
                 'green_seconds': float(self.movement_green[pos]),
                 'max_queued_red_seconds': float(self.max_movement_red[pos])}
                for pos, movement in enumerate(self.movement_ids)
            ],
        }


@Registry.register_model('dqn_lane_occupancy_reward')
class DQNLaneOccupancyRewardAgent(_CongestionVariant):
    reward_mode = 'occupancy'


@Registry.register_model('dqn_lane_queue_reward')
class DQNLaneQueueRewardAgent(_CongestionVariant):
    reward_mode = 'queue'


@Registry.register_model('dqn_upstream_queue_reward')
class DQNUpstreamQueueRewardAgent(_CongestionVariant):
    reward_mode = 'upstream_queue'


@Registry.register_model('dqn_congestion_observation')
class DQNCongestionObservationAgent(_CongestionVariant):
    augment_observation = True


@Registry.register_model('dqn_max_red_guard')
class DQNMaxRedGuardAgent(_CongestionVariant):
    control_mode = 'max_red'


@Registry.register_model('dqn_queue_clear_guard')
class DQNQueueClearGuardAgent(_CongestionVariant):
    control_mode = 'queue_clear'


@Registry.register_model('dqn_downstream_guard')
class DQNDownstreamGuardAgent(_CongestionVariant):
    control_mode = 'downstream'
