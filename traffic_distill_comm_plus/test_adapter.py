"""Synchronized phase graph tests without starting CityFlow."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from . import BASE_FEATURE_SCHEMA, FEATURE_SCHEMA
from .cityflow import CommunicationAdapter
from .collector import AtomicJSONLWriter, GraphDecisionCollector
from .data import GraphJSONLDataset, collate_graphs


def fake_world():
    def link(start, end, lane=0):
        return {"startRoad": start, "endRoad": end,
                "laneLinks": [{"startLaneIndex": lane, "endLaneIndex": 0}]}

    def signal(iid, links, phases):
        return {"id": iid, "virtual": False, "roadLinks": links,
                "trafficLight": {"lightphases": [
                    {"availableRoadLinks": phase} for phase in phases
                ]}}

    nodes = [
        signal("J", [link("a", "b"), link("c", "d"), link("a", "b2"),
                     link("a", "b", lane=1)], [[0], [0, 2, 3], [1]]),
        signal("K", [link("b", "e"), link("b2", "e")], [[], [0], [1], []]),
    ] + [{"id": iid, "virtual": True} for iid in ("srcA", "srcC", "sinkD", "sinkE")]
    roads = []
    for road, start, end, length in [
            ("a", "srcA", "J", 100), ("b", "J", "K", 100),
            ("b2", "J", "K", 200), ("c", "srcC", "J", 100),
            ("d", "J", "sinkD", 100), ("e", "K", "sinkE", 100)]:
        roads.append({
            "id": road, "startIntersection": start, "endIntersection": end,
            "lanes": [{"maxSpeed": 15.}] * (2 if road == "a" else 1),
            "points": [{"x": 0, "y": 0}, {"x": length / 2, "y": 0},
                       {"x": length, "y": 0}],
        })
    counts = {road["id"] + "_" + str(i): 0 for road in roads
              for i in range(len(road["lanes"]))}
    queues = dict(counts)
    counts["b_0"], queues["b_0"] = 4, 2
    counts["b2_0"], queues["b2_0"] = 8, 4
    engine = SimpleNamespace(time=0., counts=counts, queues=queues)
    engine.get_current_time = lambda: engine.time
    engine.get_lane_vehicle_count = lambda: dict(engine.counts)
    engine.get_lane_waiting_vehicle_count = lambda: dict(engine.queues)
    j = SimpleNamespace(
        phases=[1, 2], _current_phase=0, current_phase=1, current_phase_time=5.,
        phase_available_lanelinks=[
            [("a_0", "b_0"), ("a_0", "b2_0"), ("a_1", "b_0")],
            [("c_0", "d_0")],
        ],
    )
    k = SimpleNamespace(
        phases=[1, 2, 3], _current_phase=0, current_phase=0, current_phase_time=2.,
        phase_available_lanelinks=[[("b_0", "e_0")], [("b2_0", "e_0")], []],
    )
    return SimpleNamespace(roadnet={"roads": roads, "intersections": nodes},
                           eng=engine, id2intersection={"J": j, "K": k})


def teacher(iid, observation):
    return [{"id": "expert", "kind": "action", "action": 0,
             "quality": 1., "phase_ids": observation["phase_ids"]}]


class CommunicationAdapterTests(unittest.TestCase):
    def test_physical_phase_pairs_aggregate_parallel_roads_and_unique_lanes(self):
        graph = CommunicationAdapter(fake_world()).observe_network(0)
        self.assertEqual(graph["feature_schema"], FEATURE_SCHEMA)
        self.assertEqual([node["intersection_id"] for node in graph["nodes"]], ["J", "K"])
        self.assertTrue(all(node["feature_schema"] == BASE_FEATURE_SCHEMA for node in graph["nodes"]))
        edges = {(edge["source_phase"], edge["target_phase"]): edge
                 for edge in graph["edges"]}
        self.assertEqual(set(edges), {(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)})
        self.assertEqual(len(graph["edges"]), 5)
        for edge in graph["edges"]:
            self.assertEqual((edge["source"], edge["target"]), (0, 1))
            self.assertEqual(edge["lanes"], ["b2_0", "b_0"])
        self.assertEqual(edges[0, 0]["features"][:6], [1., .5, .5, 1.5, 1., .2])
        self.assertAlmostEqual(edges[0, 0]["features"][6], .2)
        self.assertAlmostEqual(edges[0, 0]["features"][7], .15)
        # All-red receiving phase remains a modeled potential blockage.
        self.assertEqual(edges[0, 2]["features"][:3], [1., 0., 0.])
        self.assertEqual(edges[1, 0]["features"][:3], [0., .5, 0.])
        collate_graphs([graph], require_targets=False)

    def test_actual_clearance_phase_and_static_downstream_signal(self):
        world = fake_world()
        adapter = CommunicationAdapter(world)
        first = adapter.observe_network(0)
        j = first["nodes"][0]
        self.assertEqual(j["metadata"]["actual_simulator_phase"], 0)
        self.assertEqual(j["states"][-1][0][0], 1.)
        self.assertEqual(j["states"][-1][1][0], 0.)
        self.assertEqual(j["states"][-1][0][-1], 1.)
        world.id2intersection["K"]._current_phase = 1
        world.eng.time = 10.
        second = adapter.observe_network(1)
        self.assertEqual(second["nodes"][0]["states"][-1][0][-1], 1.)

    def test_same_step_cache_masks_and_reset(self):
        world = fake_world()
        adapter = CommunicationAdapter(world, history_length=2)
        first = adapter.observe_network(0)
        masks = {"J": [False, True], "K": [True, False, False]}
        second = adapter.observe_network(0, masks)
        self.assertEqual(second["nodes"][0]["phase_mask"], [False, True])
        self.assertEqual(first["nodes"][0]["phase_mask"], [True, True])
        second["edges"][0]["features"][0] = 99.
        self.assertEqual(adapter.observe_network(0)["edges"][0]["features"][0], 1.)
        self.assertEqual(len(second["nodes"][0]["states"]), 1)
        world.eng.time = 10.
        with self.assertRaisesRegex(ValueError, "Same decision"):
            adapter.observe_network(0)
        self.assertEqual(len(adapter.observe_network(1)["nodes"][0]["states"]), 2)
        adapter.reset()
        world.eng.time = 0.
        self.assertEqual(len(adapter.observe_network(0)["nodes"][0]["states"]), 1)

    def test_reject_phase_mutation_and_incomplete_masks(self):
        world = fake_world()
        adapter = CommunicationAdapter(world)
        adapter.observe_network(0)
        world.id2intersection["K"]._current_phase = 1
        with self.assertRaisesRegex(ValueError, "Same decision"):
            adapter.observe_network(0)
        with self.assertRaisesRegex(ValueError, "exactly"):
            adapter.observe_network(1, {"J": [True, True]})
        with self.assertRaisesRegex(ValueError, "boolean"):
            adapter.observe_network(1, {"J": [1, 0], "K": [True, True, True]})

    def test_missing_measurement_and_time_reversal_fail(self):
        world = fake_world()
        adapter = CommunicationAdapter(world)
        world.eng.time = 10.
        adapter.observe_network(0)
        world.eng.time = 0.
        with self.assertRaisesRegex(ValueError, "backwards"):
            adapter.observe_network(1)
        adapter.reset()
        del world.eng.counts["b_0"]
        with self.assertRaisesRegex(ValueError, "Missing lane"):
            adapter.observe_network(0)

    def test_disconnected_controlled_node_has_empty_graph_edges(self):
        world = fake_world()
        del world.id2intersection["K"]
        graph = CommunicationAdapter(world).observe_network(0)
        self.assertEqual(len(graph["nodes"]), 1)
        self.assertEqual(graph["edges"], [])
        collate_graphs([graph], require_targets=False)


class GraphCollectorTests(unittest.TestCase):
    def test_one_line_per_snapshot_and_no_overwrite(self):
        world = fake_world()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "graph.jsonl"
            with AtomicJSONLWriter(path) as writer:
                collector = GraphDecisionCollector(
                    CommunicationAdapter(world), writer,
                    network_id="network", flow_id="flow", episode_id="episode",
                )
                graph = collector.capture(0, teacher)
                with self.assertRaisesRegex(ValueError, "already collected"):
                    collector.capture(0, teacher)
            records = GraphJSONLDataset(path)
            self.assertEqual(len(records), 1)
            self.assertEqual(len(path.read_text().splitlines()), 1)
            self.assertEqual(json.loads(path.read_text()), graph)
            batch = collate_graphs(records.records)
            self.assertEqual(batch["phase_mask"].shape[0], 2)
            self.assertTrue(batch["action_only"].all())
            with self.assertRaises(FileExistsError):
                with AtomicJSONLWriter(path):
                    pass

    def test_teacher_callback_cannot_mutate_simulator(self):
        for mutation in ("clock", "phase", "phase_time"):
            with self.subTest(mutation=mutation), TemporaryDirectory() as directory:
                world = fake_world()
                path = Path(directory) / "invalid.jsonl"
                with self.assertRaisesRegex(RuntimeError, "callback"):
                    with AtomicJSONLWriter(path) as writer:
                        collector = GraphDecisionCollector(
                            CommunicationAdapter(world), writer,
                            network_id="n", flow_id="f", episode_id="e",
                        )
                        def invalid(iid, observation):
                            if mutation == "clock":
                                world.eng.time += 1
                            elif mutation == "phase":
                                world.id2intersection["K"]._current_phase = 1
                            else:
                                world.id2intersection["K"].current_phase_time += 1
                            return teacher(iid, observation)
                        collector.capture(0, invalid)
                self.assertFalse(path.exists())

    def test_bad_teacher_alignment_and_late_failure_publish_nothing(self):
        world = fake_world()
        records = []
        collector = GraphDecisionCollector(
            CommunicationAdapter(world), SimpleNamespace(write=records.append),
            network_id="n", flow_id="f", episode_id="e",
        )
        def invalid(iid, observation):
            result = teacher(iid, observation)
            if iid == "K":
                result[0]["phase_ids"] = list(reversed(result[0]["phase_ids"]))
            return result
        with self.assertRaisesRegex(ValueError, "phase_ids"):
            collector.capture(0, invalid)
        self.assertEqual(records, [])
        collector.capture(0, teacher)
        self.assertEqual(len(records), 1)


if __name__ == "__main__":
    unittest.main()
