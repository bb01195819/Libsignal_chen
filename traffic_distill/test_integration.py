"""Small end-to-end tests without importing or starting the traffic simulator."""

import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch

from .cityflow import CityFlowMovementAdapter
from .collector import AtomicJSONLWriter, DecisionCollector, query_q_teacher
from .data import JSONLRecordDataset, collate_records
from .policy import StudentPolicy
from .model import ModelConfig, UniversalSignalStudent
from .train import _synthetic_records, check_split


def fake_world():
    def link(a, b):
        return {"startRoad": a, "endRoad": b,
                "laneLinks": [{"startLaneIndex": 0, "endLaneIndex": 0}]}

    def signal(iid, links, phases):
        return {"id": iid, "virtual": False, "roadLinks": links,
                "trafficLight": {"lightphases": [{"availableRoadLinks": p} for p in phases]}}

    nodes = [signal("J", [link("a", "b"), link("c", "d")], [[0], [0], [1]]),
             signal("K", [link("b", "e")], [[], [0]])]
    nodes += [{"id": name, "virtual": True} for name in ("srcA", "srcC", "sinkD", "sinkE")]
    roads = [{"id": road, "startIntersection": start, "endIntersection": end,
              "lanes": [{"maxSpeed": 15.}],
              "points": [{"x": 0, "y": 0}, {"x": 50, "y": 0}, {"x": 100, "y": 0}]}
             for road, start, end in [("a", "srcA", "J"), ("b", "J", "K"),
                                      ("c", "srcC", "J"), ("d", "J", "sinkD"), ("e", "K", "sinkE")]]
    counts = {road["id"] + "_0": 0 for road in roads}
    queues = dict(counts)
    counts["a_0"], queues["a_0"] = 10, 6
    engine = SimpleNamespace(time=0., get_lane_vehicle_count=lambda: dict(counts),
                             get_lane_waiting_vehicle_count=lambda: dict(queues))
    engine.get_current_time = lambda: engine.time
    j = SimpleNamespace(phases=[1, 2], _current_phase=0, current_phase=1, current_phase_time=5.,
                        phase_available_lanelinks=[[('a_0', 'b_0')], [('c_0', 'd_0')]])
    k = SimpleNamespace(phases=[1], _current_phase=0, current_phase=0, current_phase_time=2.,
                        phase_available_lanelinks=[[('b_0', 'e_0')]])
    return SimpleNamespace(roadnet={"roads": roads, "intersections": nodes}, eng=engine,
                           id2intersection={"J": j, "K": k})


class AdapterTests(unittest.TestCase):
    def test_feature_meaning_and_static_downstream_control(self):
        world = fake_world()
        adapter = CityFlowMovementAdapter(world)
        first = adapter.observe("J", 0)
        # Actual phase 0 retains a->b despite stale logical phase pointing c->d.
        expected = torch.tensor([1., .45, 0., .3, 0., .5, 0., 1.])
        torch.testing.assert_close(torch.tensor(first["states"])[0, 0], expected)
        self.assertEqual(first["states"][0][1][0], 0.)
        self.assertEqual(first["states"][0][1][7], 0.)
        self.assertEqual(first["movement_static"][0], [1., 1., 1., 1.])
        # C_out is fixed signal presence, never the neighbor's current action.
        world.id2intersection["K"]._current_phase = 1
        world.eng.time = 10.
        second = adapter.observe("J", 1)
        self.assertEqual(second["states"][-1][0][7], 1.)

    def test_history_same_step_is_idempotent_and_reset_is_required(self):
        world = fake_world()
        adapter = CityFlowMovementAdapter(world, history_length=2)
        self.assertEqual(len(adapter.observe("J", 0)["states"]), 1)
        self.assertEqual(len(adapter.observe("J", 0)["states"]), 1)
        world.eng.time = 10.
        with self.assertRaisesRegex(ValueError, "Same decision"):
            adapter.observe("J", 0)
        self.assertEqual(len(adapter.observe("J", 1)["states"]), 2)
        world.eng.time = 20.
        self.assertEqual(len(adapter.observe("J", 2)["states"]), 2)
        adapter.reset()
        world.eng.time = 0.
        self.assertEqual(len(adapter.observe("J", 0)["states"]), 1)

    def test_inference_accepts_observations_without_scenario_or_teacher_ids(self):
        torch.set_num_threads(1)
        adapter = CityFlowMovementAdapter(fake_world())
        policy = StudentPolicy(UniversalSignalStudent(ModelConfig(d_model=16, nhead=2)), adapter)
        result = policy.act(["J", "K"], 0)
        self.assertIn(result["J"], [0, 1])
        self.assertEqual(result["K"], 0)

    def test_empty_candidate_keeps_its_original_action_index(self):
        world = fake_world()
        node = next(n for n in world.roadnet["intersections"] if n["id"] == "J")
        node["trafficLight"]["lightphases"][2]["availableRoadLinks"] = []
        world.id2intersection["J"].phase_available_lanelinks[1] = []
        record = CityFlowMovementAdapter(world).observe("J", 0)
        self.assertEqual(record["phase_ids"], [1, 2])
        self.assertEqual(record["phase_movements"][1], [0, 0])
        batch = collate_records([record], require_targets=False)
        model = UniversalSignalStudent(ModelConfig(d_model=16, nhead=2)).eval()
        self.assertTrue(torch.isfinite(model(batch)["logits"]).all())

    def test_collection_roundtrip_and_no_overwrite(self):
        world = fake_world()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "episode.jsonl"
            with AtomicJSONLWriter(path) as writer:
                collector = DecisionCollector(CityFlowMovementAdapter(world), writer,
                                              network_id="net", flow_id="flow", episode_id="run1")
                def teacher(iid, observation):
                    return [{"id": "expert", "kind": "action", "action": 0,
                             "quality": 1., "phase_ids": observation["phase_ids"]}]
                collector.capture(0, teacher)
                with self.assertRaisesRegex(ValueError, "already collected"):
                    collector.capture(0, teacher)
            dataset = JSONLRecordDataset(path)
            self.assertEqual(len(dataset), 2)
            batch = collate_records(dataset.records)
            self.assertTrue(batch["action_only"].all())
            self.assertEqual(tuple(batch["phase_mask"].shape), (2, 2))
            with self.assertRaises(FileExistsError):
                with AtomicJSONLWriter(path):
                    pass
            self.assertEqual(len(JSONLRecordDataset(path)), 2)

    def test_collector_rejects_callbacks_that_advance_the_simulator(self):
        world = fake_world()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.jsonl"
            with self.assertRaisesRegex(RuntimeError, "advanced"):
                with AtomicJSONLWriter(path) as writer:
                    collector = DecisionCollector(CityFlowMovementAdapter(world), writer,
                                                  network_id="net", flow_id="flow", episode_id="run1")
                    def teacher(iid, observation):
                        world.eng.time += 1
                        return [{"id": "expert", "kind": "action", "action": 0,
                                 "quality": 1., "phase_ids": observation["phase_ids"]}]
                    collector.capture(0, teacher)
            self.assertFalse(path.exists())


class DataTests(unittest.TestCase):
    def test_split_keeps_complete_networks_and_episodes_separate(self):
        a = _synthetic_records(0, ["a"])
        b = _synthetic_records(1, ["b"])
        self.assertEqual(check_split(a, b, "network")["train_scenarios"], 2)
        with self.assertRaisesRegex(ValueError, "episodes"):
            check_split(a[:10], a[10:], "episode")
        b = copy.deepcopy(a)
        for item in b:
            item["episode_id"] = "another_run"
        with self.assertRaisesRegex(ValueError, "overlapping"):
            check_split(a, b, "network")
        check_split(a, b, "episode")

    def test_action_only_follows_selected_teacher(self):
        record = _synthetic_records(0, ["a"])[0]
        record["teachers"].append({"id": "best_action", "kind": "action", "action": 0,
                                   "quality": 10., "phase_ids": record["phase_ids"]})
        self.assertTrue(collate_records([record])["action_only"].item())
        self.assertFalse(collate_records([record], teacher_mode="mixture")["action_only"].item())

    def test_wrong_feature_schema_rejected(self):
        record = _synthetic_records(0, ["a"])[0]
        record["feature_schema"] = "different_occupancy_definition"
        with self.assertRaisesRegex(ValueError, "feature_schema"):
            collate_records([record])


class TeacherQueryTests(unittest.TestCase):
    def make_agent(self, guarded=False):
        class DQNAgent:
            pass
        class DQNSpillbackGuardAgent(DQNAgent):
            pass
        class Net(torch.nn.Linear):
            def forward(self, inputs, train=True):
                return super().forward(inputs)
        agent = DQNSpillbackGuardAgent() if guarded else DQNAgent()
        agent.inter = SimpleNamespace(phases=[1, 2])
        agent.action_space = SimpleNamespace(n=2)
        agent.phase, agent.one_hot, agent.ob_length = True, True, 4
        agent.get_ob = lambda: [[2., 3.]]
        agent.get_phase = lambda: [1]
        agent.model = Net(4, 2)
        return agent

    def test_query_matches_native_input_order_and_restores_training_mode(self):
        agent = self.make_agent()
        expected = agent.model(torch.tensor([[2., 3., 0., 1.]])).detach()[0]
        result = query_q_teacher(agent, "expert", scale=2., quality=1., expected_phase_ids=[1, 2])
        torch.testing.assert_close(torch.tensor(result["values"]), expected)
        self.assertTrue(agent.model.training)
        self.assertTrue(all(p.grad is None for p in agent.model.parameters()))

    def test_guard_policy_needs_final_action_and_emits_hard_label(self):
        agent = self.make_agent(guarded=True)
        with self.assertRaisesRegex(ValueError, "executed_action"):
            query_q_teacher(agent, "guard", scale=1., quality=1., expected_phase_ids=[1, 2])
        result = query_q_teacher(agent, "guard", scale=1., quality=1., expected_phase_ids=[1, 2],
                                 executed_action=[1])
        self.assertEqual(result["kind"], "action")
        self.assertEqual(result["action"], 1)
        self.assertNotIn("values", result)


if __name__ == "__main__":
    unittest.main()
