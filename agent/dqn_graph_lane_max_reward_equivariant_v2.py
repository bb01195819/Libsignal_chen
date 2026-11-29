"""Capacity-matched, normalized graph encoder for the lane-max DQN ablation.

This revision keeps the flat lane-max DQN observation, reward, Bellman loss,
optimizer and discrete phase action.  It retains the paper's bidirectional
message-passing and permutation-equivariant parameter sharing, while avoiding
three avoidable bottlenecks in the first discrete-action adapter:

* incoming messages are degree-normalized instead of degree-dependent sums;
* residual/LayerNorm updates preserve lane and movement information;
* movements are transformed nonlinearly before invariant phase pooling.

The edge/node update functions are shared across message-passing rounds.  This
is both a natural recurrent graph-network interpretation of Eqs. (20)-(22) and
lets the graph use a wider hidden state at approximately the flat DQN's
parameter count.
"""
import torch
from torch import nn

from common.registry import Registry
from .dqn_graph_lane_max_reward_phase_equivariant import (
    DQNGraphLaneMaxRewardPhaseEquivariantAgent,
)


class NormalizedResidualPhaseEquivariantGraphQNet(nn.Module):
    """Shared recurrent message passing with DeepSets-style phase readout."""

    def __init__(self, node_dim, edge_dim, hidden_dim, layers):
        super().__init__()
        self.layers = int(layers)
        self.node_encoder = nn.Sequential(
            nn.Linear(node_dim, hidden_dim), nn.ReLU(),
        )
        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim), nn.ReLU(),
        )

        # One shared transition is applied recurrently for every graph hop.
        self.edge_update = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.node_update = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.edge_norm = nn.LayerNorm(hidden_dim)
        self.node_norm = nn.LayerNorm(hidden_dim)

        # Apply phi to every physical movement before invariant mean pooling.
        # The flags state whether the candidate serves this movement and
        # whether the candidate is the currently active phase.
        self.movement_encoder = nn.Sequential(
            nn.Linear(hidden_dim + 2, hidden_dim), nn.ReLU(),
        )
        self.phase_value = nn.Linear(hidden_dim, 1)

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

    def _forward(self, nodes, edges, phase, edge_index, action_edge_mask,
                 physical_edge_mask):
        h = self.node_encoder(nodes)
        e = self.edge_encoder(edges)
        source, target = edge_index[0], edge_index[1]
        degree = torch.bincount(
            target, minlength=h.shape[1]
        ).to(dtype=h.dtype, device=h.device).clamp_min(1).view(1, -1, 1)

        for _ in range(self.layers):
            edge_delta = self.edge_update(
                torch.cat((e, h[:, source], h[:, target]), dim=-1)
            )
            e = self.edge_norm(e + edge_delta)
            aggregated = torch.zeros_like(h)
            aggregated.index_add_(1, target, e)
            aggregated = aggregated / degree
            node_delta = self.node_update(torch.cat((h, aggregated), dim=-1))
            h = self.node_norm(h + node_delta)

        mask = action_edge_mask.to(dtype=e.dtype, device=e.device)
        # Do not derive physical movements from the union of phase masks.
        # A few heterogeneous Xuancheng signals expose lane links but have
        # empty availableRoadLinks for every controllable phase.  Their phase
        # service flags must remain zero while their actual forward lane links
        # still participate in the invariant readout.
        physical = physical_edge_mask.to(device=e.device, dtype=torch.bool)
        physical_edges = e[:, physical]
        physical_mask = mask[:, physical]
        if physical_edges.shape[1] == 0:
            raise ValueError('graph topology has no physical forward movements')

        batch, movements, hidden = physical_edges.shape
        actions = physical_mask.shape[0]
        movement_state = physical_edges[:, None].expand(
            batch, actions, movements, hidden
        )
        served = physical_mask[None, :, :, None].expand(batch, -1, -1, -1)
        current = phase.to(dtype=e.dtype, device=e.device)
        current = current[:, :, None, None].expand(-1, -1, movements, -1)
        encoded = self.movement_encoder(
            torch.cat((movement_state, served, current), dim=-1)
        )
        return self.phase_value(encoded.mean(dim=2)).squeeze(-1)


@Registry.register_model('dqn_graph_lane_max_reward_equivariant_v2')
class DQNGraphLaneMaxRewardEquivariantV2Agent(
        DQNGraphLaneMaxRewardPhaseEquivariantAgent):
    """Normalized, residual and capacity-matched graph lane-max DQN."""

    def _init_action_edge_mask(self):
        super()._init_action_edge_mask()
        source, target = self.graph_edge_index
        physical = [
            self.graph_edge_movement[pos] >= 0 and
            self.graph_lanes[source[pos]] in self.graph_incoming_lanes and
            self.graph_lanes[target[pos]] not in self.graph_incoming_lanes
            for pos in range(len(self.graph_edge_movement))
        ]
        self.graph_physical_edge_mask_tensor = torch.as_tensor(
            physical, dtype=torch.bool
        )

    @staticmethod
    def _graph_parameter_count(node_dim, edge_dim, phase_dim, action_dim,
                               hidden_dim, layers):
        del phase_dim, action_dim, layers
        node_encoder = (node_dim + 1) * hidden_dim
        edge_encoder = (edge_dim + 1) * hidden_dim
        edge_update = 4 * hidden_dim * hidden_dim + 2 * hidden_dim
        node_update = 3 * hidden_dim * hidden_dim + 2 * hidden_dim
        normalizers = 4 * hidden_dim
        movement_encoder = hidden_dim * hidden_dim + 3 * hidden_dim
        phase_value = hidden_dim + 1
        return (node_encoder + edge_encoder + edge_update + node_update +
                normalizers + movement_encoder + phase_value)

    def _build_model(self):
        if not hasattr(self, 'graph_edge_index_tensor'):
            self._init_graph_topology()
        if not hasattr(self, 'graph_action_edge_mask_tensor'):
            self._init_action_edge_mask()
        hidden = self._select_hidden_dim()
        return NormalizedResidualPhaseEquivariantGraphQNet(
            self.node_feature_dim, self.edge_feature_dim, hidden,
            self.graph_layers,
        )

    def _q_values(self, inputs, model, train=False):
        return model(
            inputs['nodes'], inputs['edges'], inputs['phase'],
            self.graph_edge_index_tensor,
            self.graph_action_edge_mask_tensor,
            self.graph_physical_edge_mask_tensor,
            train=train,
        )

    def get_control_diagnostics(self):
        result = super().get_control_diagnostics()
        result.update({
            'graph_readout': 'movement_deepsets_mean',
            'graph_aggregation': 'degree_normalized_mean',
            'graph_residual_norm': True,
            'graph_recurrent_updates': True,
        })
        return result
