#!/usr/bin/env python3
"""Regression tests for the paper-aligned discrete-DQN graph adapter."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.dqn_graph_lane_max_reward_phase_equivariant import (
    DQNGraphLaneMaxRewardPhaseEquivariantAgent,
    PhaseEquivariantGraphQNet,
)


class PhaseEquivariantGraphQNetTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.net = PhaseEquivariantGraphQNet(2, 1, hidden_dim=7, layers=2)
        self.nodes = torch.tensor([[[4., 1.], [1., 1.], [0., 0.], [0., 0.]]])
        # Two forward/reverse movements followed by four self loops.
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

    def _q(self, nodes=None, edges=None, phase=None, edge_index=None,
           action_mask=None):
        return self.net(
            self.nodes if nodes is None else nodes,
            self.edges if edges is None else edges,
            self.phase if phase is None else phase,
            self.edge_index if edge_index is None else edge_index,
            self.action_mask if action_mask is None else action_mask,
        )

    def test_output_shape_and_finite_values(self):
        values = self._q()
        self.assertEqual(tuple(values.shape), (1, 2))
        self.assertTrue(torch.isfinite(values).all())

    def test_node_reindexing_preserves_q_values(self):
        permutation = torch.tensor([1, 0, 3, 2])
        inverse = torch.empty_like(permutation)
        inverse[permutation] = torch.arange(len(permutation))
        reordered = self._q(
            nodes=self.nodes[:, permutation],
            edge_index=inverse[self.edge_index],
        )
        self.assertTrue(torch.allclose(self._q(), reordered, atol=1e-6))

    def test_action_relabeling_relabels_q_values(self):
        permutation = torch.tensor([1, 0])
        relabeled = self._q(
            phase=self.phase[:, permutation],
            action_mask=self.action_mask[permutation],
        )
        self.assertTrue(torch.allclose(
            self._q()[:, permutation], relabeled, atol=1e-6
        ))

    def test_no_traffic_is_finite(self):
        values = self._q(nodes=torch.zeros_like(self.nodes))
        self.assertTrue(torch.isfinite(values).all())


class PhaseMaskAndCapacityTests(unittest.TestCase):
    def _agent(self):
        agent = object.__new__(DQNGraphLaneMaxRewardPhaseEquivariantAgent)
        agent.id = 'junction'
        agent.graph_lanes = ['in_a', 'in_b', 'out_a', 'out_b']
        agent.graph_incoming_lanes = {'in_a', 'in_b'}
        agent.graph_edge_index = np.asarray([
            [0, 2, 1, 3, 0, 1, 2, 3],
            [2, 0, 3, 1, 0, 1, 2, 3],
        ], dtype=np.int64)
        agent.graph_edge_movement = np.asarray(
            [0, 0, 1, 1, -1, -1, -1, -1], dtype=np.int64
        )
        agent.graph_phase_movements = [{0}, {1}]
        agent.action_space = SimpleNamespace(n=2)
        return agent

    def test_phase_masks_select_only_forward_physical_edges(self):
        agent = self._agent()
        agent._init_action_edge_mask()
        np.testing.assert_array_equal(agent.graph_action_edge_mask, np.asarray([
            [1, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0, 0],
        ], dtype=np.float32))

    def test_phase_without_lane_links_has_zero_served_mask(self):
        agent = self._agent()
        agent.graph_phase_movements.append(set())
        agent.action_space = SimpleNamespace(n=3)
        agent._init_action_edge_mask()
        np.testing.assert_array_equal(
            agent.graph_action_edge_mask[2],
            np.zeros(8, dtype=np.float32),
        )

    def test_parameter_formula_matches_constructed_network(self):
        hidden, layers = 7, 2
        network = PhaseEquivariantGraphQNet(2, 1, hidden, layers)
        actual = sum(parameter.numel() for parameter in network.parameters())
        expected = DQNGraphLaneMaxRewardPhaseEquivariantAgent._graph_parameter_count(
            2, 1, 2, 2, hidden, layers
        )
        self.assertEqual(actual, expected)

    def test_hidden_selection_is_nearest_flat_parameter_count(self):
        agent = self._agent()
        agent.node_feature_dim = 2
        agent.edge_feature_dim = 1
        agent.ob_length = 20
        agent.graph_hidden_dim_max = 64
        agent.graph_layers = 2
        selected = agent._select_hidden_dim()
        expected = min(range(1, 65), key=lambda hidden: abs(
            agent._graph_parameter_count(2, 1, 2, 2, hidden, 2) -
            agent._flat_parameter_count(20, 2)
        ))
        self.assertEqual(selected, expected)


if __name__ == '__main__':
    unittest.main(verbosity=2)
