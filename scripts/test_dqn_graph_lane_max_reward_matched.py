#!/usr/bin/env python3
"""No-simulator regression tests for the strict matched graph encoder."""
import random
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.dqn_graph_lane_max_reward_matched import DQNGraphLaneMaxRewardAgent


class MatchedGraphStateTests(unittest.TestCase):
    def _agent(self):
        agent = object.__new__(DQNGraphLaneMaxRewardAgent)
        agent.graph_lanes = ['in_0', 'out_0']
        agent.graph_incoming_lanes = {'in_0'}
        agent.graph_edge_movement = np.asarray([0, 0, -1, -1], dtype=np.int64)
        agent.graph_phase_movements = [{0}, set()]
        agent.action_space = SimpleNamespace(n=2)
        return agent

    def test_only_incoming_raw_counts_are_observed(self):
        agent = self._agent()
        requests = []
        agent.world = SimpleNamespace(get_info=lambda name: (
            requests.append(name) or {'in_0': 3, 'out_0': 99}
        ))
        state = agent._dynamic_graph_state()
        self.assertEqual(requests, ['lane_count'])
        np.testing.assert_array_equal(
            state['nodes'], np.asarray([[3., 1.], [0., 0.]], dtype=np.float32)
        )

    def test_edges_are_phase_only(self):
        agent = self._agent()
        state = {'nodes': np.asarray([[3., 1.], [0., 0.]], dtype=np.float32)}
        encoded = agent._network_input([state], [0])
        self.assertEqual(tuple(encoded['edges'].shape), (1, 4, 1))
        self.assertTrue(torch.equal(encoded['edges'][0, :, 0], torch.tensor([1., 1., 0., 0.])))

    def test_hidden_selection_is_nearest_parameter_match(self):
        agent = self._agent()
        agent.ob_length = 20
        agent.graph_hidden_dim_max = 64
        agent.graph_layers = 2
        hidden = agent._select_hidden_dim()
        expected = min(
            range(1, 65),
            key=lambda value: abs(agent._graph_parameter_count(
                2, 1, 2, 2, value, 2
            ) - agent._flat_parameter_count(20, 2)),
        )
        self.assertEqual(hidden, expected)
        self.assertEqual(
            agent.graph_parameter_count,
            agent._graph_parameter_count(2, 1, 2, 2, hidden, 2),
        )


class MatchedGraphLossTests(unittest.TestCase):
    def test_train_uses_flat_dqn_whole_q_mse(self):
        class ToyNet(nn.Module):
            def __init__(self, weights):
                super().__init__()
                self.layer = nn.Linear(1, 3, bias=False)
                with torch.no_grad():
                    self.layer.weight.copy_(torch.tensor(weights, dtype=torch.float32))

            def forward(self, value, train=True):
                return self.layer(value)

        agent = object.__new__(DQNGraphLaneMaxRewardAgent)
        agent.model = ToyNet([[1.], [2.], [3.]])
        agent.target_model = ToyNet([[4.], [5.], [6.]])
        state = torch.tensor([[1.], [2.]])
        next_state = torch.tensor([[2.], [1.]])
        rewards = torch.tensor([1., -1.])
        actions = torch.tensor([0, 2])
        agent._batchwise = lambda samples: (state, next_state, rewards, actions)
        agent._q_values = lambda value, model, train=False: model(value, train=train)
        agent.replay_buffer = [None, None]
        agent.batch_size = 2
        agent.gamma = .5
        agent.epsilon = 0.
        agent.epsilon_min = 0.
        agent.epsilon_decay = .995
        agent.grad_clip = 1.
        agent.optimizer = torch.optim.SGD(agent.model.parameters(), lr=0.)

        with torch.no_grad():
            target = rewards + .5 * agent.target_model(next_state).max(dim=1).values
            target_f = agent.model(state).clone()
            target_f[0, 0] = target[0]
            target_f[1, 2] = target[1]
            expected = F.mse_loss(agent.model(state), target_f).item()
        random.seed(0)
        observed = float(agent.train())
        self.assertAlmostEqual(observed, expected, places=6)


if __name__ == '__main__':
    unittest.main(verbosity=2)
