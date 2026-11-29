#!/usr/bin/env python3
"""Focused regression tests; run inside the LibSignal Docker environment."""
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.dqn_spillback_guard import DQNSpillbackGuardAgent
from world.world_cityflow import Intersection


def fake_agent():
    agent = object.__new__(DQNSpillbackGuardAgent)
    engine = SimpleNamespace(time=0, get_current_time=lambda: engine.time,
                             set_tl_phase=lambda iid, phase: None)
    inter = SimpleNamespace(id='test', phases=[1, 2], yellow_phase_id=[0],
                            current_phase=0, _current_phase=1,
                            action_before_yellow=None, action_executed=None,
                            current_phase_time=0, yellow_phase_time=5,
                            if_sumo=False, eng=engine)
    # Exercise the real World's transition code including clearance.
    inter._change_phase = lambda *a, **kw: Intersection._change_phase(inter, *a, **kw)
    counts = {'a_0': 2, 'a_1': 0, 'b_0': 2}
    world = SimpleNamespace(eng=engine, interval=1,
                            get_info=lambda name: counts)
    agent.world, agent.inter = world, inter
    agent.guard_lanes = ['a_0', 'a_1', 'b_0']
    agent.local_guard_lanes = ['a_0', 'a_1']
    agent.context_lanes = ['b_0']
    agent.local_guard_mask = np.array([True, True, False])
    agent.lane_capacity = np.array([2., 2., 2.])
    agent.link_lanes = [('a_0',), ('b_0',)]
    agent.link_demand_lanes = [('a_0',), ('b_0',)]
    agent.roadlink_ids = [0, 1]
    agent.phase_links = [{0}, {1}]
    agent.link_actions = [[0], [1]]
    agent.full_threshold, agent.release_threshold = .85, .70
    agent.grace_seconds, agent.duration_scale = 30, 60
    agent.penalty_weight, agent.penalty_cap = 12, 10
    agent.max_red, agent.min_green = 120, 10
    agent._clear_guard_state()
    return agent, engine, inter, counts


class GuardTests(unittest.TestCase):
    def test_red_timer_uses_actual_green_not_requested_action(self):
        ag, eng, inter, counts = fake_agent()
        eng.time = 120
        ag._update_guard_state()
        self.assertEqual(ag._guard_action([0])[0], 1)
        inter._current_phase = 0  # clearance: target is not yet green
        inter.action_before_yellow = 1
        eng.time = 125
        ag._update_guard_state()
        self.assertEqual(ag.red_seconds[1], 125)
        self.assertEqual(ag._guard_action([0])[0], 1)
        inter._current_phase, inter.current_phase = 2, 1
        eng.time = 126
        ag._update_guard_state()
        self.assertEqual(ag.red_seconds[1], 0)
        self.assertEqual(ag._guard_action([0])[0], 1)  # minimum green

    def test_individual_full_lane_counts_and_update_is_idempotent(self):
        ag, eng, inter, counts = fake_agent()
        counts['b_0'] = 0
        eng.time = 60
        ag._update_guard_state()
        self.assertGreater(ag.last_spillback_penalty, 0)
        self.assertLessEqual(ag.last_spillback_penalty, ag.penalty_cap)
        before = ag.full_seconds.copy()
        ag._update_guard_state()
        np.testing.assert_equal(ag.full_seconds, before)
        counts['a_0'] = 0
        eng.time = 61
        ag._update_guard_state()
        self.assertEqual(ag.last_spillback_penalty, 0)

    def test_one_full_lane_is_not_diluted_and_penalty_is_capped(self):
        ag, eng, inter, counts = fake_agent()
        counts.update({'a_0': 2, 'a_1': 0, 'b_0': 0})
        eng.time = 3600
        ag._update_guard_state()
        self.assertEqual(ag.last_spillback_penalty, ag.penalty_cap)

    def test_empty_demand_does_not_force_phase(self):
        ag, eng, inter, counts = fake_agent()
        counts.update({k: 0 for k in counts})
        eng.time = 3600
        self.assertEqual(ag._guard_action([0])[0], 0)
        self.assertFalse(ag.red_seconds.any())

    def test_upstream_context_keeps_standard_red_limit_and_is_not_rewarded(self):
        ag, eng, inter, counts = fake_agent()
        counts.update({'a_0': 0, 'a_1': 0, 'b_0': 2})
        eng.time = 45
        ag._update_guard_state()
        self.assertEqual(ag._guard_action([0])[0], 0)
        self.assertEqual(ag.last_spillback_penalty, 0)
        eng.time = 120
        ag._update_guard_state()
        self.assertEqual(ag._guard_action([0])[0], 1)

    def test_real_clearance_and_guard_prevent_permanent_red(self):
        ag, eng, inter, counts = fake_agent()
        selected = 0
        green_run = 0
        observed_runs = []
        for step in range(1000):
            if step % 10 == 0:
                selected = int(ag._guard_action([0])[0])
            previous = inter._current_phase
            Intersection.step(inter, selected, 1)
            eng.time += 1
            ag._update_guard_state()
            if inter._current_phase == 0:
                if green_run:
                    observed_runs.append(green_run)
                green_run = 0
            else:
                green_run += 1
        self.assertTrue(np.all(ag.green_seconds > 0))
        self.assertLessEqual(max(ag.max_red_observed), 135)
        self.assertGreater(ag.guard_overrides, 0)
        self.assertTrue(all(n >= 10 for n in observed_runs))

    def test_xuancheng_uses_original_phase_zero_and_legal_flow(self):
        root = Path(__file__).resolve().parents[1]
        source = json.loads((root / 'data/raw_data/xuancheng/roadnet_xuancheng250319.json').read_text())
        config = json.loads(
            (root / 'configs/sim/cityflow_xuancheng_0403h00_odr_guard.cfg').read_text()
        )
        self.assertEqual(
            config['roadnetFile'],
            'raw_data/xuancheng/roadnet_xuancheng250319.json',
        )
        target = next(i for i in source['intersections']
                      if i['id'] == '34180200006536')
        phases = target['trafficLight']['lightphases']
        self.assertEqual(phases[0]['availableRoadLinks'], [8, 0, 4, 12])
        self.assertTrue(set(phases[0]['availableRoadLinks']) <=
                        set.intersection(*[
                            set(p['availableRoadLinks']) for p in phases[1:]
                        ]))

        flows = json.loads((
            root / 'data/raw_data/xuancheng/'
            'flow_2023_04_03_first_hour_cityflow_signal_legal.json'
        ).read_text())
        forbidden = {
            ('34180200732', '34180200724'),
            ('34180200732', '34180200728'),
            ('34180204340', '34180202076_1'),
        }
        used = {(a, b) for flow in flows for a, b in zip(flow['route'], flow['route'][1:])}
        self.assertFalse(used & forbidden)


if __name__ == '__main__':
    unittest.main(verbosity=2)
