#!/usr/bin/env python3
"""Regression tests for the adequate-capacity equivariant V3 graph DQN."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.dqn_graph_lane_max_reward_equivariant_v3 import (
    DuelingPhaseEquivariantGraphQNet,
)


class EquivariantV3NetworkTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        self.net = DuelingPhaseEquivariantGraphQNet(2, 1, 16, 2)
        self.nodes = torch.tensor([[[.4, 1.], [.1, 1.], [0., 0.], [0., 0.]]])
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
        self.physical = torch.tensor([1, 0, 1, 0, 0, 0, 0, 0]).bool()

    def _q(self, **updates):
        values = dict(
            nodes=self.nodes, edges=self.edges, phase=self.phase,
            edge_index=self.edge_index, action_edge_mask=self.action_mask,
            physical_edge_mask=self.physical,
        )
        values.update(updates)
        return self.net(**values)

    def test_output_finite_and_differentiable(self):
        q = self._q()
        self.assertEqual(tuple(q.shape), (1, 2))
        self.assertTrue(torch.isfinite(q).all())
        q.square().mean().backward()
        self.assertTrue(all(
            p.grad is None or torch.isfinite(p.grad).all()
            for p in self.net.parameters()
        ))

    def test_node_permutation_invariance(self):
        permutation = torch.tensor([1, 0, 3, 2])
        inverse = torch.empty_like(permutation)
        inverse[permutation] = torch.arange(len(permutation))
        torch.testing.assert_close(
            self._q(),
            self._q(nodes=self.nodes[:, permutation],
                    edge_index=inverse[self.edge_index]),
            atol=1e-6, rtol=1e-6,
        )

    def test_action_relabeling_equivariance(self):
        permutation = torch.tensor([1, 0])
        torch.testing.assert_close(
            self._q()[:, permutation],
            self._q(phase=self.phase[:, permutation],
                    action_edge_mask=self.action_mask[permutation]),
            atol=1e-6, rtol=1e-6,
        )

    def test_empty_service_mapping_is_finite(self):
        q = self._q(action_edge_mask=torch.zeros_like(self.action_mask))
        self.assertTrue(torch.isfinite(q).all())

    def test_value_stream_responds_to_absolute_demand(self):
        low = self._q(nodes=self.nodes * torch.tensor([[[.1, 1.]]]))
        high_nodes = self.nodes.clone()
        high_nodes[..., 0] *= 10
        high = self._q(nodes=high_nodes)
        self.assertFalse(torch.allclose(low, high))

    def test_local_node_updates_ignore_cross_lane_edges_at_node_aggregation(self):
        local = DuelingPhaseEquivariantGraphQNet(2, 1, 16, 2, local_node_updates=True)
        local.load_state_dict(self.net.state_dict())
        state = (self.nodes, self.edges, self.phase, self.edge_index, self.action_mask, self.physical)
        changed = self.edges.clone()
        changed[:, :4] += 20
        captures = []
        handle = local.node_updates[-1].register_forward_pre_hook(
            lambda module, args: captures.append(args[0].detach().clone())
        )
        original = local(*state)
        altered = local(self.nodes, changed, *state[2:])
        handle.remove()
        torch.testing.assert_close(captures[0], captures[1], rtol=0, atol=0)
        self.assertFalse(torch.allclose(original, altered))


if __name__ == '__main__':
    unittest.main(verbosity=2)
