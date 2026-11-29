#!/usr/bin/env python3
"""Unit tests for the normalized residual phase-equivariant graph DQN."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.dqn_graph_lane_max_reward_equivariant_v2 import (
    DQNGraphLaneMaxRewardEquivariantV2Agent,
    NormalizedResidualPhaseEquivariantGraphQNet,
)


class EquivariantV2NetworkTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.net = NormalizedResidualPhaseEquivariantGraphQNet(
            2, 1, hidden_dim=10, layers=2
        )
        self.nodes = torch.tensor([[[4., 1.], [1., 1.], [0., 0.], [0., 0.]]])
        self.edge_index = torch.tensor([
            [0, 2, 1, 3, 0, 1, 2, 3],
            [2, 0, 3, 1, 0, 1, 2, 3],
        ])
        self.edges = torch.tensor([[[1.], [1.], [0.], [0.],
                                    [0.], [0.], [0.], [0.]]])
        self.phase = torch.tensor([[1., 0.]])
        self.action_mask = torch.tensor([
            [1., 0., 0., 0., 0., 0., 0., 0.],
            [0., 0., 1., 0., 0., 0., 0., 0.],
        ])
        self.physical_mask = torch.tensor(
            [1, 0, 1, 0, 0, 0, 0, 0], dtype=torch.bool
        )

    def _q(self, **overrides):
        values = {
            'nodes': self.nodes,
            'edges': self.edges,
            'phase': self.phase,
            'edge_index': self.edge_index,
            'action_edge_mask': self.action_mask,
            'physical_edge_mask': self.physical_mask,
        }
        values.update(overrides)
        return self.net(**values)

    def test_output_is_finite_and_has_one_value_per_action(self):
        q_values = self._q()
        self.assertEqual(tuple(q_values.shape), (1, 2))
        self.assertTrue(torch.isfinite(q_values).all())

    def test_node_reindexing_preserves_q_values(self):
        permutation = torch.tensor([1, 0, 3, 2])
        inverse = torch.empty_like(permutation)
        inverse[permutation] = torch.arange(len(permutation))
        actual = self._q(
            nodes=self.nodes[:, permutation],
            edge_index=inverse[self.edge_index],
        )
        torch.testing.assert_close(actual, self._q(), atol=1e-6, rtol=1e-6)

    def test_action_relabeling_relabels_q_values(self):
        permutation = torch.tensor([1, 0])
        actual = self._q(
            phase=self.phase[:, permutation],
            action_edge_mask=self.action_mask[permutation],
        )
        torch.testing.assert_close(
            actual, self._q()[:, permutation], atol=1e-6, rtol=1e-6
        )

    def test_duplicate_messages_do_not_change_degree_normalized_result(self):
        # Duplicating every edge leaves both incoming means and physical
        # movement means unchanged.
        actual = self._q(
            edges=torch.cat((self.edges, self.edges), dim=1),
            edge_index=torch.cat((self.edge_index, self.edge_index), dim=1),
            action_edge_mask=torch.cat(
                (self.action_mask, self.action_mask), dim=1
            ),
            physical_edge_mask=torch.cat(
                (self.physical_mask, self.physical_mask), dim=0
            ),
        )
        torch.testing.assert_close(actual, self._q(), atol=1e-6, rtol=1e-6)

    def test_gradients_are_finite_and_nonzero(self):
        loss = self._q().square().mean()
        loss.backward()
        gradients = [p.grad for p in self.net.parameters() if p.grad is not None]
        self.assertTrue(all(torch.isfinite(item).all() for item in gradients))
        self.assertGreater(sum(float(item.abs().sum()) for item in gradients), 0)

    def test_empty_phase_service_masks_still_use_physical_movements(self):
        q_values = self._q(action_edge_mask=torch.zeros_like(self.action_mask))
        self.assertTrue(torch.isfinite(q_values).all())
        # With no served movements, candidates remain distinguishable only by
        # whether they are the currently active phase.
        self.assertNotEqual(float(q_values[0, 0]), float(q_values[0, 1]))


class EquivariantV2CapacityTests(unittest.TestCase):
    def test_parameter_formula_matches_network(self):
        hidden = 10
        network = NormalizedResidualPhaseEquivariantGraphQNet(2, 1, hidden, 2)
        actual = sum(parameter.numel() for parameter in network.parameters())
        expected = DQNGraphLaneMaxRewardEquivariantV2Agent._graph_parameter_count(
            2, 1, 4, 4, hidden, 2
        )
        self.assertEqual(actual, expected)

    def test_hidden_is_nearest_flat_parameter_count(self):
        agent = object.__new__(DQNGraphLaneMaxRewardEquivariantV2Agent)
        agent.node_feature_dim = 2
        agent.edge_feature_dim = 1
        agent.ob_length = 20
        agent.action_space = SimpleNamespace(n=4)
        agent.graph_hidden_dim_max = 64
        agent.graph_layers = 2
        selected = agent._select_hidden_dim()
        expected = min(range(1, 65), key=lambda hidden: abs(
            agent._graph_parameter_count(2, 1, 4, 4, hidden, 2) -
            agent._flat_parameter_count(20, 4)
        ))
        self.assertEqual(selected, expected)
        self.assertGreaterEqual(selected, 9)


if __name__ == '__main__':
    unittest.main(verbosity=2)
