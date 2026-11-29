"""Independent adversarial checks for synchronous phase communication.

These checks use hand-built tensors: no teacher checkpoints or traffic
simulator are needed, and they make no claim about traffic performance.
"""

import copy
import unittest

import torch
import torch.nn.functional as F

from .model import CommunicationConfig, CommunicationStudent


def communication_batch():
    generator = torch.Generator().manual_seed(13)
    incidence = torch.tensor([
        [[1., 0., 1., 0.], [0., 1., 0., 1.], [1., 1., 0., 0.]],
        [[1., 0., 0., 1.], [0., 1., 1., 0.], [0., 0., 1., 1.]],
        [[1., 1., 0., 0.], [0., 0., 1., 1.], [1., 0., 0., 1.]],
    ])
    states = torch.rand(3, 2, 4, 8, generator=generator)
    states[:, :, :, 0] = incidence[:, None, 0, :]
    return {
        "states": states,
        "history_mask": torch.ones(3, 2, dtype=torch.bool),
        "movement_mask": torch.ones(3, 4, dtype=torch.bool),
        "movement_static": torch.rand(3, 4, 4, generator=generator),
        "phase_movements": incidence,
        "phase_mask": torch.ones(3, 3, dtype=torch.bool),
        "topology": torch.rand(3, 7, generator=generator),
        "context": torch.rand(3, 2, generator=generator),
        "current_phase_mask": torch.tensor([[True, False, False]] * 3),
        "current_phase_known": torch.ones(3, dtype=torch.bool),
        "graph_index": torch.tensor([0, 0, 1]),
        "edge_index": torch.tensor([[0, 1, 0, 0], [0, 1, 0, 1],
                                    [0, 1, 1, 0], [0, 1, 2, 2]]),
        "edge_features": torch.tensor([
            [1., 1., 1., 1., 1., .1, .2, .1],
            [1., 0., 0., 1., 1., .1, .2, .1],
            [0., 1., 0., 1., 1., .1, .2, .1],
            [1., 1., 1., 1., 1., .1, .2, .1],
        ]),
    }


class CommunicationModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(19)
        self.model = CommunicationStudent(CommunicationConfig(
            d_model=16, nhead=2, spatial_layers=1, dropout=0.,
        )).eval()
        # These inherited checks exercise a learned, active communication
        # branch. Cold-start zero-gate behavior has separate enhancement tests.
        with torch.no_grad():
            self.model.communication_scale.fill_(.3)

    def test_node_permutation_and_edge_remapping(self):
        batch = communication_batch()
        expected = self.model(batch, return_attention=True)
        permutation = torch.tensor([2, 0, 1])
        inverse = permutation.argsort()
        changed = copy.deepcopy(batch)
        for key in ("states", "history_mask", "movement_mask", "movement_static",
                    "phase_movements", "phase_mask", "topology", "context",
                    "current_phase_mask", "current_phase_known", "graph_index"):
            changed[key] = batch[key][permutation]
        changed["edge_index"][:, :2] = inverse[batch["edge_index"][:, :2]]
        actual = self.model(changed, return_attention=True)
        torch.testing.assert_close(expected["logits"][permutation], actual["logits"],
                                   atol=1e-6, rtol=1e-5)
        for key in ("incoming_attention", "outgoing_attention"):
            torch.testing.assert_close(expected[key], actual[key], atol=1e-6, rtol=1e-5)

    def test_each_nodes_phase_permutation_and_edge_remapping(self):
        batch = communication_batch()
        expected = self.model(batch, return_attention=True)
        permutations = torch.tensor([[2, 0, 1], [1, 2, 0], [2, 1, 0]])
        inverse = permutations.argsort(-1)
        changed = copy.deepcopy(batch)
        for node, permutation in enumerate(permutations):
            for key in ("phase_movements", "phase_mask", "current_phase_mask"):
                changed[key][node] = batch[key][node, permutation]
        edges = batch["edge_index"]
        changed["edge_index"][:, 2] = inverse[edges[:, 0], edges[:, 2]]
        changed["edge_index"][:, 3] = inverse[edges[:, 1], edges[:, 3]]
        actual = self.model(changed, return_attention=True)
        torch.testing.assert_close(expected["logits"].gather(1, permutations), actual["logits"],
                                   atol=1e-6, rtol=1e-5)
        for key in ("incoming_attention", "outgoing_attention"):
            torch.testing.assert_close(expected[key], actual[key], atol=1e-6, rtol=1e-5)

    def test_movement_permutation_preserves_messages_and_logits(self):
        batch = communication_batch()
        changed = copy.deepcopy(batch)
        permutation = torch.tensor([3, 0, 2, 1])
        changed["states"] = batch["states"][:, :, permutation]
        changed["movement_mask"] = batch["movement_mask"][:, permutation]
        changed["movement_static"] = batch["movement_static"][:, permutation]
        changed["phase_movements"] = batch["phase_movements"][:, :, permutation]
        expected = self.model(batch, return_attention=True)
        actual = self.model(changed, return_attention=True)
        for key in ("logits", "incoming_attention", "outgoing_attention"):
            torch.testing.assert_close(expected[key], actual[key], atol=1e-6, rtol=1e-5)

    def test_disconnected_graph_isolation(self):
        batch = communication_batch()
        expected = self.model(batch)["logits"]
        changed = copy.deepcopy(batch)
        changed["states"][2] *= 20
        changed["context"][2] += 30
        actual = self.model(changed)["logits"]
        torch.testing.assert_close(expected[:2], actual[:2], atol=0, rtol=0)
        self.assertGreater(float((expected[2] - actual[2]).abs().max()), 1e-6)

    def test_cross_snapshot_edges_are_rejected(self):
        batch = communication_batch()
        batch["edge_index"][0, 1] = 2
        with self.assertRaisesRegex(ValueError, "crosses independent"):
            self.model(batch)

    def test_remote_states_affect_both_directions_with_finite_gradients(self):
        for receiver, sender, expected_channel in ((0, 1, "outgoing"), (1, 0, "incoming")):
            with self.subTest(receiver=receiver):
                self.model.zero_grad()
                batch = communication_batch()
                batch["states"].requires_grad_()
                logits = self.model(batch)["logits"]
                logits[receiver, 0].backward()
                gradient = batch["states"].grad
                self.assertTrue(torch.isfinite(gradient).all())
                self.assertGreater(float(gradient[sender].abs().sum()), 1e-9)
                self.assertEqual(float(gradient[2].abs().sum()), 0.)
                channel = getattr(self.model, expected_channel)
                self.assertGreater(float(channel.value.weight.grad.abs().sum()), 1e-9)
                self.assertTrue(all(torch.isfinite(parameter.grad).all()
                                    for parameter in self.model.parameters()
                                    if parameter.grad is not None))

    def test_disabled_communication_equals_local_backbone(self):
        batch = communication_batch()
        self.model.config.communication_enabled = False
        self.model.config.heuristic_enabled = False
        expected = self.model.local(batch)["logits"]
        actual = self.model(batch, return_attention=True)
        torch.testing.assert_close(expected, actual["logits"], atol=0, rtol=0)
        self.assertEqual(float(actual["incoming_attention"].sum()), 0.)
        self.assertEqual(float(actual["outgoing_attention"].sum()), 0.)

    def test_edge_plus_null_weights_normalize_per_receiver_head(self):
        batch = communication_batch()
        output = self.model(batch, return_attention=True)
        nodes, phases = batch["phase_mask"].shape
        edges = batch["edge_index"]
        for direction, node_column, phase_column in (("incoming", 1, 3), ("outgoing", 0, 2)):
            total = output[direction + "_null_attention"].reshape(nodes * phases, -1).clone()
            receivers = edges[:, node_column] * phases + edges[:, phase_column]
            total.index_add_(0, receivers, output[direction + "_attention"])
            torch.testing.assert_close(total, torch.ones_like(total), atol=1e-6, rtol=1e-6)

    def test_all_masked_neighbor_edges_have_zero_weight_and_local_scores(self):
        batch = communication_batch()
        self.model.config.heuristic_enabled = False
        batch["edge_index"] = batch["edge_index"][:1]
        batch["edge_features"] = batch["edge_features"][:1]
        batch["phase_mask"][1, 0] = False
        expected = self.model.local(batch)["logits"]
        actual = self.model(batch, return_attention=True)
        torch.testing.assert_close(expected, actual["logits"], atol=0, rtol=0)
        for direction in ("incoming", "outgoing"):
            self.assertEqual(float(actual[direction + "_attention"].sum()), 0.)
            self.assertTrue((actual[direction + "_null_attention"] == 1).all())
        self.assertNotEqual(self.model.act(batch)[1].item(), 0)

    def test_empty_graph_keeps_local_scores_and_finite_nulls(self):
        batch = communication_batch()
        self.model.config.heuristic_enabled = False
        batch["edge_index"] = torch.empty(0, 4, dtype=torch.long)
        batch["edge_features"] = torch.empty(0, 8)
        expected = self.model.local(batch)["logits"]
        actual = self.model(batch, return_attention=True)
        torch.testing.assert_close(expected, actual["logits"], atol=0, rtol=0)
        self.assertTrue(torch.isfinite(actual["incoming_null_attention"]).all())
        self.assertEqual(tuple(actual["incoming_attention"].shape), (0, 2))

    def test_labels_and_future_actions_are_never_model_inputs(self):
        batch = communication_batch()
        expected = self.model(batch)["logits"]
        batch.update(teacher_target=torch.full((3, 3), float("nan")),
                     hard_target=torch.tensor([999, 999, 999]),
                     teacher_actions=torch.tensor([-1, -1, -1]),
                     future_actions=torch.tensor([2, 1, 0]))
        actual = self.model(batch)["logits"]
        torch.testing.assert_close(expected, actual, atol=0, rtol=0)

    def test_one_round_cannot_read_two_hop_neighbor_but_two_rounds_can(self):
        for rounds in (1, 2):
            with self.subTest(rounds=rounds):
                torch.manual_seed(19)
                self.model = CommunicationStudent(CommunicationConfig(
                    d_model=16, nhead=2, spatial_layers=1, dropout=0.,
                    communication_rounds=rounds,
                )).eval()
                with torch.no_grad():
                    self.model.communication_scale.fill_(.3)
                batch = communication_batch()
                batch["graph_index"][:] = 0
                batch["edge_index"] = torch.cat((batch["edge_index"],
                                                torch.tensor([[1, 2, 0, 0]])))
                batch["edge_features"] = torch.cat((batch["edge_features"],
                                                   batch["edge_features"][:1]))
                batch["states"].requires_grad_()
                self.model(batch)["logits"][0, 0].backward()
                two_hop_gradient = float(batch["states"].grad[2].abs().sum())
                if rounds == 1:
                    self.assertEqual(two_hop_gradient, 0.)
                else:
                    self.assertGreater(two_hop_gradient, 1e-9)

    def test_all_red_and_single_legal_candidate_remain_finite(self):
        batch = communication_batch()
        batch["phase_movements"][0, 0] = 0
        batch["states"][0, :, :, 0] = 0
        batch["phase_mask"][0, 1:] = False
        output = self.model(batch, return_attention=True)
        self.assertTrue(torch.isfinite(output["logits"]).all())
        self.assertEqual(self.model.act(batch)[0].item(), 0)
        output["logits"][0, 0].backward()
        self.assertTrue(all(torch.isfinite(parameter.grad).all()
                            for parameter in self.model.parameters()
                            if parameter.grad is not None))

    def test_nan_padding_cannot_contaminate_actual_phase_intents(self):
        batch = communication_batch()
        expected = self.model(batch)["logits"]
        padded = copy.deepcopy(batch)
        padded["states"] = F.pad(batch["states"], (0, 0, 0, 2, 0, 2), value=float("nan"))
        padded["history_mask"] = F.pad(batch["history_mask"], (0, 2), value=False)
        padded["movement_mask"] = F.pad(batch["movement_mask"], (0, 2), value=False)
        padded["phase_mask"] = F.pad(batch["phase_mask"], (0, 2), value=False)
        padded["current_phase_mask"] = F.pad(batch["current_phase_mask"], (0, 2), value=False)
        padded["movement_static"] = F.pad(batch["movement_static"], (0, 0, 0, 2), value=float("nan"))
        padded["phase_movements"] = F.pad(batch["phase_movements"], (0, 2, 0, 2), value=float("nan"))
        actual = self.model(padded)["logits"]
        torch.testing.assert_close(expected, actual[:, :3], atol=1e-6, rtol=1e-5)
        self.assertTrue(torch.isfinite(actual).all())


if __name__ == "__main__":
    unittest.main()
