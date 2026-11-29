"""Capacity-matched graph encoder ablation for lane-max-reward DQN.

This agent intentionally consumes exactly the traffic observation available to
``dqn_lane_max_reward``: incoming lane counts and the current phase.  It only
replaces the position-sensitive flat MLP encoder with the local lane/movement
graph encoder used by the full-state experiment.
"""
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_

from common.registry import Registry
from .dqn_graph_lane_max_reward import (
    DQNGraphLaneMaxRewardFullStateAgent,
    GraphLaneMaxQNet,
)


@Registry.register_model('dqn_graph_lane_max_reward')
class DQNGraphLaneMaxRewardAgent(DQNGraphLaneMaxRewardFullStateAgent):
    """Graph-only, parameter-matched counterpart of ``dqn_lane_max_reward``."""

    # Raw count and static incoming-lane indicator.  The latter is topology,
    # not a traffic observation; it distinguishes an empty incoming lane from
    # an outgoing graph node whose dynamic value is deliberately fixed at zero.
    node_feature_dim = 2
    edge_feature_dim = 1  # phase-service mask only

    def __init__(self, world, rank):
        p = Registry.mapping['model_mapping']['setting'].param
        self.graph_hidden_dim_max = int(p.get('graph_hidden_dim_max', 64))
        if self.graph_hidden_dim_max < 1:
            raise ValueError('graph_hidden_dim_max must be positive')
        super().__init__(world, rank)
        print(
            'Matched graph parameters '
            f'intersection={self.id} hidden={self.graph_hidden_dim} '
            f'flat={self.flat_parameter_count} graph={self.graph_parameter_count}'
        )

    @staticmethod
    def _flat_parameter_count(input_dim, action_dim):
        # Exact parameter count of DQNNet(input_dim, action_dim), without
        # constructing a temporary module and perturbing the torch RNG state.
        return ((input_dim * 20 + 20) + (20 * 20 + 20) +
                (20 * action_dim + action_dim))

    @staticmethod
    def _graph_parameter_count(node_dim, edge_dim, phase_dim, action_dim,
                               hidden_dim, layers):
        # Exact parameter count of GraphLaneMaxQNet.  Keeping this arithmetic
        # local makes the per-intersection model selection deterministic.
        node_encoder = (node_dim + 1) * hidden_dim
        edge_update = ((2 * hidden_dim + edge_dim) * hidden_dim + hidden_dim +
                       hidden_dim * hidden_dim + hidden_dim)
        node_update = (2 * hidden_dim * hidden_dim + hidden_dim +
                       hidden_dim * hidden_dim + hidden_dim)
        q_head = ((hidden_dim + phase_dim) * hidden_dim + hidden_dim +
                  hidden_dim * action_dim + action_dim)
        return node_encoder + layers * (edge_update + node_update) + q_head

    def _select_hidden_dim(self):
        target = self._flat_parameter_count(self.ob_length, self.action_space.n)
        candidates = range(1, self.graph_hidden_dim_max + 1)
        hidden = min(
            candidates,
            key=lambda value: abs(self._graph_parameter_count(
                self.node_feature_dim, self.edge_feature_dim,
                self.action_space.n, self.action_space.n, value,
                self.graph_layers,
            ) - target),
        )
        graph_count = self._graph_parameter_count(
            self.node_feature_dim, self.edge_feature_dim,
            self.action_space.n, self.action_space.n, hidden,
            self.graph_layers,
        )
        self.flat_parameter_count = target
        self.graph_parameter_count = graph_count
        self.graph_hidden_dim = hidden
        return hidden

    def _build_model(self):
        if not hasattr(self, 'graph_edge_index_tensor'):
            self._init_graph_topology()
        hidden = self._select_hidden_dim()
        return GraphLaneMaxQNet(
            self.node_feature_dim, self.edge_feature_dim, self.action_space.n,
            self.action_space.n, hidden, self.graph_layers,
        )

    def _dynamic_graph_state(self):
        # Do not query lane_waiting_count or any outgoing-lane traffic value.
        # The raw incoming counts are exactly the observation used by flat DQN.
        counts = self.world.get_info('lane_count')
        values = np.asarray([
            counts.get(lane, 0.0) if lane in self.graph_incoming_lanes else 0.0
            for lane in self.graph_lanes
        ], dtype=np.float32)
        incoming = np.asarray([
            lane in self.graph_incoming_lanes for lane in self.graph_lanes
        ], dtype=np.float32)
        return {'nodes': np.stack((values, incoming), axis=1)}

    def _network_input(self, observations, phases):
        nodes = np.stack([item['nodes'] for item in observations]).astype(np.float32)
        phase = self._phase_one_hot(phases)
        served = np.zeros((len(observations), len(self.graph_edge_movement), 1), dtype=np.float32)
        phase_indexes = np.argmax(phase, axis=1)
        for batch, phase_index in enumerate(phase_indexes):
            movements = self.graph_phase_movements[phase_index]
            served[batch, :, 0] = np.asarray(
                [movement in movements for movement in self.graph_edge_movement], dtype=np.float32
            )
        return {
            'nodes': torch.as_tensor(nodes, dtype=torch.float32),
            'edges': torch.as_tensor(served, dtype=torch.float32),
            'phase': torch.as_tensor(phase, dtype=torch.float32),
        }

    def train(self):
        """Match DQNAgent.train's whole-Q-vector MSE target exactly."""
        samples = random.sample(self.replay_buffer, self.batch_size)
        state, next_state, rewards, actions = self._batchwise(samples)
        target_next = self._q_values(next_state, self.target_model, train=False)
        target = rewards + self.gamma * torch.max(target_next, dim=1)[0]
        target_f = self._q_values(state, self.model, train=False)
        for index, action in enumerate(actions):
            target_f[index][action] = target[index]
        loss = F.mse_loss(self._q_values(state, self.model, train=True), target_f)
        self.optimizer.zero_grad()
        loss.backward()
        clip_grad_norm_(self.model.parameters(), self.grad_clip)
        self.optimizer.step()
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        return loss.detach().cpu().numpy()

    def get_control_diagnostics(self):
        result = super().get_control_diagnostics()
        result.update({
            'graph_hidden_dim': self.graph_hidden_dim,
            'flat_parameter_count': self.flat_parameter_count,
            'graph_parameter_count': self.graph_parameter_count,
        })
        return result
