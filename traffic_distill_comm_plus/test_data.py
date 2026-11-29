"""Snapshot integrity, masking and graph-balanced training invariants."""

import copy
import json
from pathlib import Path
import tempfile
import unittest

import torch

from .data import GraphJSONLDataset, collate_graphs, validate_graph_record
from .losses import distillation_loss
from .train import _synthetic_records, check_split, graph_distillation_loss


class GraphDataTests(unittest.TestCase):
    def setUp(self):
        self.graphs = _synthetic_records(1, ["network_A", "network_B"])
        self.graph = self.graphs[0]

    def test_graph_offsets_do_not_connect_snapshots(self):
        second = self.graphs[24]
        batch = collate_graphs([self.graph, second])
        offset = len(self.graph["nodes"])
        split = len(self.graph["edges"])
        self.assertEqual(batch["states"].shape[0], offset + len(second["nodes"]))
        self.assertTrue((batch["edge_index"][:split, :2] < offset).all())
        self.assertTrue((batch["edge_index"][split:, :2] >= offset).all())
        source, target = batch["edge_index"][:, :2].unbind(-1)
        self.assertTrue((batch["graph_index"][source] == batch["graph_index"][target]).all())
        self.assertEqual(batch["metadata"][offset]["network_id"], "network_B")

    def test_isolated_graph_and_optional_inference_metadata(self):
        graph = {"feature_schema": self.graph["feature_schema"],
                 "nodes": [copy.deepcopy(self.graph["nodes"][0])], "edges": []}
        del graph["nodes"][0]["teachers"]
        batch = collate_graphs([graph], require_targets=False)
        self.assertEqual(tuple(batch["edge_index"].shape), (0, 4))
        self.assertEqual(tuple(batch["edge_features"].shape), (0, 8))
        self.assertNotIn("teacher_target", batch)

    def test_exact_current_phase_clearance_and_missing_flags(self):
        graph = copy.deepcopy(self.graph)
        graph["nodes"][1]["metadata"]["actual_simulator_phase"] = 999
        del graph["nodes"][2]["metadata"]["actual_simulator_phase"]
        batch = collate_graphs([graph])
        self.assertEqual(batch["current_phase_known"].tolist(), [True, True, False])
        self.assertEqual(batch["current_phase_mask"].sum(-1).tolist(), [1, 0, 0])
        self.assertTrue(batch["current_phase_mask"][0, 0])

    def test_mixed_snapshot_step_or_time_is_rejected(self):
        for kind in ("step", "node_time", "root_time"):
            graph = copy.deepcopy(self.graph)
            if kind == "step":
                graph["nodes"][0]["step"] = graph["step"] + 1
            elif kind == "node_time":
                graph["nodes"][0]["metadata"]["simulator_time"] = 10
            else:
                graph["simulator_time"] = 10
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "snapshot|simulator_time"):
                validate_graph_record(graph)

    def test_invalid_edge_indices_duplicates_and_features(self):
        variants = [
            ("source", -1), ("target", len(self.graph["nodes"])),
            ("source_phase", True), ("target_phase", 99),
            ("features", [1, 1, 1, 0, 1, .1, .5, .5]),
            ("features", [.1, .1, .2, 1, 1, .1, .5, .5]),
            ("features", [0, 0, 0, 1, 1, .1, .5, .5]),
            ("features", [1, 1, 1, 1, 1, .1, float("nan"), .5]),
        ]
        for key, value in variants:
            graph = copy.deepcopy(self.graph)
            graph["edges"][0][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                validate_graph_record(graph)
        graph = copy.deepcopy(self.graph)
        graph["edges"].append(copy.deepcopy(graph["edges"][0]))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_graph_record(graph)

    def test_invalid_schema_node_identity_and_teacher_alignment(self):
        graph = copy.deepcopy(self.graph)
        graph["feature_schema"] = "unicorn_cityflow_proxy_v1"
        with self.assertRaisesRegex(ValueError, "feature_schema"):
            validate_graph_record(graph)
        graph = copy.deepcopy(self.graph)
        graph["nodes"][1]["intersection_id"] = graph["nodes"][0]["intersection_id"]
        with self.assertRaisesRegex(ValueError, "unique"):
            validate_graph_record(graph)
        graph = copy.deepcopy(self.graph)
        graph["nodes"][0]["teachers"][0]["phase_ids"] = [3, 2]
        with self.assertRaisesRegex(ValueError, "phase_ids"):
            validate_graph_record(graph)

    def test_jsonl_line_errors_are_actionable(self):
        with tempfile.TemporaryDirectory(prefix="distill-comm-data-") as directory:
            path = Path(directory) / "graphs.jsonl"
            with path.open("w", encoding="utf-8") as output:
                output.write(json.dumps(self.graph) + "\n{}\n")
            with self.assertRaisesRegex(ValueError, r"graphs.jsonl:2:.*feature_schema"):
                GraphJSONLDataset(str(path))

    def test_network_flow_and_episode_splits_reject_leaks(self):
        with self.assertRaisesRegex(ValueError, "episodes"):
            check_split([self.graph], [self.graphs[1]], "episode")
        changed = copy.deepcopy(self.graph)
        changed["episode_id"] = "independent_run"
        for split_by in ("network", "flow"):
            with self.subTest(split_by=split_by), self.assertRaisesRegex(ValueError, "overlapping"):
                check_split([self.graph], [changed], split_by)
        self.assertEqual(check_split([self.graph], [changed], "episode")["val_episodes"], 1)
        self.assertEqual(check_split([self.graph], [self.graphs[24]], "network")["val_scenarios"], 1)

    def test_synthetic_topology_stays_fixed_within_network(self):
        first = self.graph["nodes"]
        for graph in self.graphs[:24]:
            self.assertEqual(len(graph["nodes"]), len(first))
            for before, after in zip(first, graph["nodes"]):
                self.assertEqual(before["phase_ids"], after["phase_ids"])
                self.assertEqual(before["phase_movements"], after["phase_movements"])


class GraphLossTests(unittest.TestCase):
    def test_each_snapshot_has_equal_weight_and_finite_gradient(self):
        logits = torch.tensor([[0., 2.], [1., 0.], [1., 0.], [1., 0.]], requires_grad=True)
        target = torch.tensor([[.1, .9], [.9, .1], [.9, .1], [.9, .1]])
        mask = torch.ones_like(logits, dtype=torch.bool)
        graph_index = torch.tensor([0, 1, 1, 1])
        loss = graph_distillation_loss(logits, target, mask, graph_index)["loss"]
        first = distillation_loss(logits[:1], target[:1], mask[:1])["loss"]
        second = distillation_loss(logits[1:], target[1:], mask[1:])["loss"]
        torch.testing.assert_close(loss, (first + second) / 2)
        self.assertFalse(torch.isclose(loss, distillation_loss(logits, target, mask)["loss"]))
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        torch.testing.assert_close(logits.grad[1], logits.grad[2])

    def test_mixed_action_and_q_labels_preserve_local_loss_semantics(self):
        logits = torch.tensor([[1., 0.], [0., 2.], [1., -1.]])
        target = torch.tensor([[1., 0.], [.1, .9], [.8, .2]])
        mask = torch.ones_like(logits, dtype=torch.bool)
        hard = torch.tensor([0, 1, -100])
        action = torch.tensor([True, False, False])
        actual = graph_distillation_loss(logits, target, mask, torch.tensor([0, 1, 1]),
                                         hard_target=hard, action_only=action)
        losses = [distillation_loss(logits[:1], target[:1], mask[:1], hard[:1], action_only=action[:1]),
                  distillation_loss(logits[1:], target[1:], mask[1:], hard[1:], action_only=action[1:])]
        for key in actual:
            torch.testing.assert_close(actual[key], (losses[0][key] + losses[1][key]) / 2)


if __name__ == "__main__":
    unittest.main()
