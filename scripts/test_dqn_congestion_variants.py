#!/usr/bin/env python3
"""No-training regression tests for the independent congestion variants."""
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.dqn_congestion_variants import (
    DQNCongestionObservationAgent,
    DQNDownstreamGuardAgent,
    DQNLaneOccupancyRewardAgent,
    DQNLaneQueueRewardAgent,
    DQNUpstreamQueueRewardAgent,
    DQNMaxRedGuardAgent,
    DQNQueueClearGuardAgent,
)


def fake_agent(cls):
    agent = object.__new__(cls)
    engine = SimpleNamespace(time=0, get_current_time=lambda: engine.time)
    info = {
        'lane_count': {'a_0': 0, 'b_0': 0, 'c_0': 0, 'x_0': 0, 'y_0': 0},
        'lane_waiting_count': {'a_0': 0, 'b_0': 0, 'c_0': 0},
        'lane_vehicles': {'a_0': [], 'b_0': [], 'c_0': []},
    }
    vehicle_info = {}
    engine.get_vehicle_info = lambda vehicle: vehicle_info[vehicle]
    world = SimpleNamespace(
        eng=engine,
        get_info=lambda name: info[name],
    )
    inter = SimpleNamespace(
        id='test', phases=[1, 2], yellow_phase_id=[0], _current_phase=1,
        current_phase=0, action_before_yellow=None,
        phase_available_roadlinks=[[0], [1]],
        roadlinks=[('a', 'x'), ('b', 'y')],
    )
    agent.world, agent.inter, agent.id = world, inter, 'test'
    agent.local_lanes = ['a_0', 'b_0']
    agent.feeder_lanes = ['c_0']
    agent.out_lanes = ['x_0', 'y_0']
    agent.lane_capacity = {lane: 2 for lane in agent.local_lanes + agent.feeder_lanes + agent.out_lanes}
    agent.phase_links = [{0}, {1}]
    agent.movement_ids = [0, 1]
    agent.movement_in_lanes = [('a_0',), ('b_0',)]
    agent.movement_out_lanes = [('x_0',), ('y_0',)]
    agent.movement_actions = [[0], [1]]
    agent.pair_to_movement = {('a', 'x'): 0, ('b', 'y'): 1}
    agent.lane_actions = {'a_0': {0}, 'b_0': {1}}
    agent.full_threshold, agent.release_threshold = .85, .70
    agent.queue_threshold, agent.grace_seconds = 10, 30
    agent.duration_scale, agent.penalty_weight, agent.penalty_cap = 60, 4, 10
    agent.max_red, agent.min_green, agent.max_clear = 120, 10, 30
    agent.downstream_full = .85
    agent._clear_control_state()
    return agent, engine, info, vehicle_info


class CongestionVariantTests(unittest.TestCase):
    def test_lane_occupancy_reward_is_not_diluted_by_empty_sibling(self):
        agent, engine, info, _ = fake_agent(DQNLaneOccupancyRewardAgent)
        info['lane_count']['a_0'] = 2
        engine.time = 60
        agent._update_control_state()
        self.assertGreater(agent.last_penalty, 0)
        self.assertLessEqual(agent.last_penalty, 10)
        self.assertEqual(agent.local_full_seconds.tolist(), [60, 0])

    def test_absolute_queue_reward_triggers_at_ten_waiting_vehicles(self):
        agent, engine, info, _ = fake_agent(DQNLaneQueueRewardAgent)
        info['lane_waiting_count']['b_0'] = 10
        engine.time = 60
        agent._update_control_state()
        self.assertGreater(agent.last_penalty, 0)
        self.assertLessEqual(agent.last_penalty, 10)

    def test_upstream_reward_sees_queue_beyond_short_local_road(self):
        agent, engine, info, _ = fake_agent(DQNUpstreamQueueRewardAgent)
        info['lane_waiting_count']['c_0'] = 10
        engine.time = 60
        agent._update_control_state()
        self.assertGreater(agent.last_penalty, 0)
        self.assertEqual(agent.local_queue.sum(), 0)

    def test_observation_features_include_local_feeder_red_and_downstream(self):
        agent, engine, info, _ = fake_agent(DQNCongestionObservationAgent)
        info['lane_count'].update({'a_0': 2, 'x_0': 2})
        info['lane_waiting_count'].update({'a_0': 1, 'c_0': 5})
        engine.time = 10
        agent._update_control_state()
        features = agent._observation_features()
        self.assertEqual(len(features), 2 * 2 + 1 + 2 * 2)
        self.assertEqual(features[0], 1)
        self.assertEqual(features[-2], 1)

    def test_route_aware_max_red_guard_selects_actual_turn(self):
        agent, engine, info, vehicles = fake_agent(DQNMaxRedGuardAgent)
        info['lane_waiting_count']['b_0'] = 1
        info['lane_vehicles']['b_0'] = ['vehicle_b']
        vehicles['vehicle_b'] = {'running': '1', 'speed': '0', 'road': 'b', 'route': 'b y'}
        engine.time = 120
        agent._update_control_state()
        self.assertEqual(int(agent._control_action([0])[0]), 1)
        self.assertEqual(agent.route_demand_fallbacks, 0)

    def test_queue_clear_guard_holds_selected_phase_for_bounded_window(self):
        agent, engine, info, vehicles = fake_agent(DQNQueueClearGuardAgent)
        info['lane_waiting_count']['b_0'] = 10
        info['lane_vehicles']['b_0'] = ['vehicle_b']
        vehicles['vehicle_b'] = {'running': '1', 'speed': '0', 'road': 'b', 'route': 'b y'}
        engine.time = 30
        self.assertEqual(int(agent._control_action([0])[0]), 1)
        self.assertEqual(agent._clear_until, 60)
        engine.time = 40
        info['lane_waiting_count']['b_0'] = 0
        self.assertEqual(int(agent._control_action([0])[0]), 1)

    def test_downstream_guard_rejects_full_output_when_safe_demand_exists(self):
        agent, engine, info, _ = fake_agent(DQNDownstreamGuardAgent)
        info['lane_waiting_count'].update({'a_0': 2, 'b_0': 2})
        info['lane_count']['x_0'] = 2
        engine.time = 10
        self.assertEqual(int(agent._control_action([0])[0]), 1)

    def test_real_target_has_complete_phase_coverage(self):
        root = Path(__file__).resolve().parents[1]
        roadnet = json.loads((root / 'data/raw_data/xuancheng/roadnet_xuancheng250319.json').read_text())
        target = next(node for node in roadnet['intersections']
                      if node['id'] == '34180200006536')
        phases = target['trafficLight']['lightphases'][1:]
        covered = set().union(*(set(phase['availableRoadLinks']) for phase in phases))
        self.assertEqual(covered, set(range(len(target['roadLinks']))))


if __name__ == '__main__':
    unittest.main(verbosity=2)
