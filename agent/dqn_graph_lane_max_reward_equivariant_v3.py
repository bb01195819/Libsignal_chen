"""Performance-oriented graph lane-max DQN with equivariant phase advantages.

V2 established that strict parameter matching starves the graph encoder and
that per-lane LayerNorm can erase absolute congestion magnitude.  V3 keeps the
same lane-count information, reward and DQN target, but gives the graph a
practical hidden width, geometry-normalizes counts, uses independent residual
message-passing layers, and separates graph value from phase advantage.
"""
import random

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_

from common.registry import Registry
from .flow_balanced_replay import FlowBalancedReplay
from .zero_discharge_replay import ZeroDischargeReplay
from .dqn_graph_lane_max_reward_equivariant_v2 import (
    DQNGraphLaneMaxRewardEquivariantV2Agent,
)


class DuelingPhaseEquivariantGraphQNet(nn.Module):
    """Residual graph encoder plus shared movement-conditioned advantages."""

    def __init__(self, node_dim, edge_dim, hidden_dim, layers, local_node_updates=False):
        super().__init__()
        self.local_node_updates = local_node_updates
        self.node_encoder = nn.Sequential(
            nn.Linear(node_dim, hidden_dim), nn.ReLU(),
        )
        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim), nn.ReLU(),
        )
        self.edge_updates = nn.ModuleList()
        self.node_updates = nn.ModuleList()
        for _ in range(layers):
            self.edge_updates.append(nn.Sequential(
                nn.Linear(3 * hidden_dim, hidden_dim), nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            ))
            self.node_updates.append(nn.Sequential(
                nn.Linear(2 * hidden_dim, hidden_dim), nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            ))

        # A movement retains its final edge and endpoint-node context before
        # any invariant pooling takes place.
        self.movement_encoder = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim), nn.ReLU(),
        )
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.advantage_head = nn.Sequential(
            nn.Linear(2 * hidden_dim + 2, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, nodes, edges, phase, edge_index, action_edge_mask,
                physical_edge_mask, train=True):
        if not train:
            with torch.no_grad():
                return self._forward(
                    nodes, edges, phase, edge_index, action_edge_mask,
                    physical_edge_mask,
                )
        return self._forward(
            nodes, edges, phase, edge_index, action_edge_mask,
            physical_edge_mask,
        )

    @staticmethod
    def _masked_mean(mask, values):
        # mask: [actions, movements], values: [batch, movements, hidden]
        numerator = torch.einsum('am,bmh->bah', mask, values)
        denominator = mask.sum(dim=1).clamp_min(1).view(1, -1, 1)
        return numerator / denominator

    def _forward(self, nodes, edges, phase, edge_index, action_edge_mask,
                 physical_edge_mask):
        h = self.node_encoder(nodes)
        e = self.edge_encoder(edges)
        source, target = edge_index[0], edge_index[1]
        message_mask = source == target if self.local_node_updates else slice(None)
        message_target = target[message_mask]
        degree = torch.bincount(
            message_target, minlength=h.shape[1]
        ).to(dtype=h.dtype, device=h.device).clamp_min(1).view(1, -1, 1)

        for edge_update, node_update in zip(
                self.edge_updates, self.node_updates):
            edge_delta = edge_update(
                torch.cat((e, h[:, source], h[:, target]), dim=-1)
            )
            e = F.relu(e + edge_delta)
            aggregated = torch.zeros_like(h)
            aggregated.index_add_(1, message_target, e[:, message_mask])
            aggregated = aggregated / degree
            node_delta = node_update(torch.cat((h, aggregated), dim=-1))
            h = F.relu(h + node_delta)

        physical = physical_edge_mask.to(device=e.device, dtype=torch.bool)
        if not bool(physical.any()):
            raise ValueError('graph topology has no physical forward movements')
        movement = self.movement_encoder(torch.cat(
            (e[:, physical], h[:, source[physical]], h[:, target[physical]]),
            dim=-1,
        ))
        served_mask = action_edge_mask.to(
            dtype=e.dtype, device=e.device
        )[:, physical]
        other_mask = 1.0 - served_mask
        served = self._masked_mean(served_mask, movement)
        other = self._masked_mean(other_mask, movement)
        served_fraction = served_mask.mean(dim=1).view(1, -1, 1)
        served_fraction = served_fraction.expand(nodes.shape[0], -1, -1)
        current = phase.to(dtype=e.dtype, device=e.device).unsqueeze(-1)

        advantage = self.advantage_head(torch.cat(
            (served, other, served_fraction, current), dim=-1
        )).squeeze(-1)
        value = self.value_head(h.mean(dim=1))
        return value + advantage - advantage.mean(dim=1, keepdim=True)


@Registry.register_model('dqn_graph_lane_max_reward_equivariant_v3')
class DQNGraphLaneMaxRewardEquivariantV3Agent(
        DQNGraphLaneMaxRewardEquivariantV2Agent):
    """Adequate-capacity graph DQN; no longer a parameter-matched ablation."""

    def __init__(self, world, rank):
        settings = Registry.mapping['model_mapping']['setting'].param
        self.v3_node_feature_clip = float(
            settings.get('graph_v3_node_feature_clip', 2.0)
        )
        self.v3_local_node_updates = settings.get('graph_v3_local_node_updates', False)
        if self.v3_node_feature_clip <= 0:
            raise ValueError('graph_v3_node_feature_clip must be positive')
        self._action_counts = None
        self._q_gap_sum = 0.0
        self._q_gap_count = 0
        self._last_gradient_norm = 0.0
        super().__init__(world, rank)
        if settings.get("graph_v3_flow_balanced_replay", False):
            self.replay_buffer = FlowBalancedReplay(self.buffer_size)
        if settings.get("zero_discharge_replay", False):
            self.replay_buffer = ZeroDischargeReplay(self.buffer_size)
        self._clear_policy_diagnostics()

    def _build_model(self):
        if not hasattr(self, 'graph_edge_index_tensor'):
            self._init_graph_topology()
        if not hasattr(self, 'graph_action_edge_mask_tensor'):
            self._init_action_edge_mask()
        # graph_hidden_dim is configured explicitly for V3.  Do not invoke the
        # matched model's hidden-size search.
        hidden = int(self.graph_hidden_dim)
        model = DuelingPhaseEquivariantGraphQNet(
            self.node_feature_dim, self.edge_feature_dim, hidden,
            self.graph_layers, local_node_updates=self.v3_local_node_updates,
        )
        self.flat_parameter_count = self._flat_parameter_count(
            self.ob_length, self.action_space.n
        )
        self.graph_parameter_count = sum(p.numel() for p in model.parameters())
        return model

    def _dynamic_graph_state(self):
        counts = self.world.get_info('lane_count')
        values = np.asarray([
            counts.get(lane, 0.0) / self.graph_lane_capacity[index]
            if lane in self.graph_incoming_lanes else 0.0
            for index, lane in enumerate(self.graph_lanes)
        ], dtype=np.float32)
        values = np.clip(values, 0.0, self.v3_node_feature_clip)
        incoming = np.asarray([
            lane in self.graph_incoming_lanes for lane in self.graph_lanes
        ], dtype=np.float32)
        return {'nodes': np.stack((values, incoming), axis=1)}

    def _clear_policy_diagnostics(self):
        if hasattr(self, 'action_space'):
            self._action_counts = np.zeros(self.action_space.n, dtype=np.int64)
        self._q_gap_sum = 0.0
        self._q_gap_count = 0

    def reset(self):
        super().reset()
        self._clear_policy_diagnostics()

    def sample(self):
        action = np.random.randint(0, self.action_space.n, self.sub_agents)
        if self._action_counts is not None:
            self._action_counts[int(action[0])] += 1
        return action

    def get_action(self, ob, phase, test=False):
        if not test and np.random.rand() <= self.epsilon:
            return self.sample()
        inputs = self._network_input([ob], phase)
        values = self._q_values(inputs, self.model, train=False)
        action = int(torch.argmax(values, dim=1).item())
        if self._action_counts is not None:
            self._action_counts[action] += 1
        if values.shape[1] > 1:
            top = torch.topk(values[0], k=2).values
            self._q_gap_sum += float((top[0] - top[1]).item())
            self._q_gap_count += 1
        return np.asarray([action])

    def remember(self, *args, **kwargs):
        if isinstance(self.replay_buffer, ZeroDischargeReplay):
            self.replay_buffer.event = self.world.traffic_observation.event_by_junction[self.id]
        return super().remember(*args, **kwargs)

    def begin_replay_flow(self, flow):
        if isinstance(self.replay_buffer, ZeroDischargeReplay):
            self.replay_buffer.begin_episode()
        if isinstance(self.replay_buffer, FlowBalancedReplay):
            self.replay_buffer.begin(flow)

    def train(self):
        if isinstance(self.replay_buffer, (FlowBalancedReplay, ZeroDischargeReplay)):
            samples = self.replay_buffer.sample(self.batch_size)
        else:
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
        gradient_norm = clip_grad_norm_(self.model.parameters(), self.grad_clip)
        self._last_gradient_norm = float(gradient_norm)
        self.optimizer.step()
        if self.epsilon > self.epsilon_min:
            self.epsilon = max(self.epsilon_min,
                               self.epsilon * self.epsilon_decay)
        return loss.detach().cpu().numpy()

    def get_control_diagnostics(self):
        result = super().get_control_diagnostics()
        if isinstance(self.replay_buffer, FlowBalancedReplay) and self.replay_buffer.flow:
            buf = self.replay_buffer
            result.update(replay_flow_count=len(buf.groups),
                          replay_stored={f: len(g) for f, g in buf.groups.items()},
                          replay_drawn={f: buf.drawn[f] for f in buf.groups})
        if isinstance(self.replay_buffer, ZeroDischargeReplay):
            buf = self.replay_buffer
            result.update(replay_size=len(buf), replay_events=len(buf.event_slots),
                          replay_drawn=buf.drawn, replay_events_drawn=buf.events_drawn,
                          replay_updates=buf.updates)
        counts = self._action_counts.tolist() if self._action_counts is not None else []
        total = sum(counts)
        result.update({
            'variant': type(self).__name__,
            'graph_readout': 'dueling_movement_phase_equivariant',
            'graph_hidden_dim': int(self.graph_hidden_dim),
            'graph_v3_local_node_updates': self.v3_local_node_updates,
            'action_counts': counts,
            'max_action_fraction': max(counts) / total if total else 0.0,
            'mean_greedy_q_gap': (
                self._q_gap_sum / self._q_gap_count
                if self._q_gap_count else 0.0
            ),
            'last_gradient_norm': self._last_gradient_norm,
        })
        return result
