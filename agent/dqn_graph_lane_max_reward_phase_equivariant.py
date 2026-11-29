"""Paper-aligned message-passing encoder with a discrete-DQN action adapter.

The paper keeps an embedding for every graph node and performs permutation-
invariant *local* edge aggregation.  For LibSignal's discrete phase action we
retain those embeddings and score each candidate phase from the movements it
serves.  This avoids the global mean pooling used by the earlier graph
ablations while keeping the observation and DQN training loop identical to
``dqn_lane_max_reward``.
"""
import numpy as np
import torch
from torch import nn

from common.registry import Registry
from .dqn_graph_lane_max_reward_matched import DQNGraphLaneMaxRewardAgent


class PhaseEquivariantGraphQNet(nn.Module):
    """Message-passing graph followed by a shared per-phase Q scorer."""

    def __init__(self, node_dim, edge_dim, hidden_dim, layers):
        super().__init__()
        self.node_encoder = nn.Sequential(
            nn.Linear(node_dim, hidden_dim), nn.ReLU(),
        )
        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim), nn.ReLU(),
        )
        self.edge_updates = nn.ModuleList()
        self.node_updates = nn.ModuleList()
        for _ in range(layers):
            # Paper Eq. (20): update an edge from its previous value and the
            # source/destination node embeddings.
            self.edge_updates.append(nn.Sequential(
                nn.Linear(3 * hidden_dim, hidden_dim), nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            ))
            # Paper Eqs. (21)-(22): sum incoming edges, then update the node.
            self.node_updates.append(nn.Sequential(
                nn.Linear(2 * hidden_dim, hidden_dim), nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            ))

        # The paper uses a continuous DDPG actor.  LibSignal instead needs one
        # discrete Q-value per legal phase, so every phase uses this same
        # scorer.  "served" and "other" retain the action/movement relation.
        self.phase_scorer = nn.Sequential(
            nn.Linear(2 * hidden_dim + 1, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, nodes, edges, phase, edge_index, action_edge_mask,
                train=True):
        if not train:
            with torch.no_grad():
                return self._forward(
                    nodes, edges, phase, edge_index, action_edge_mask
                )
        return self._forward(nodes, edges, phase, edge_index, action_edge_mask)

    def _forward(self, nodes, edges, phase, edge_index, action_edge_mask):
        h = self.node_encoder(nodes)
        e = self.edge_encoder(edges)
        source, target = edge_index[0], edge_index[1]
        for edge_update, node_update in zip(
                self.edge_updates, self.node_updates):
            e = edge_update(torch.cat((e, h[:, source], h[:, target]), dim=-1))
            aggregated = torch.zeros_like(h)
            aggregated.index_add_(1, target, e)
            h = node_update(torch.cat((h, aggregated), dim=-1))

        # action_edge_mask: [actions, directed edges].  Only physical forward
        # lane links are selected; reverse communication edges and self loops
        # remain in message passing but are not double-counted in the readout.
        mask = action_edge_mask.to(dtype=e.dtype, device=e.device)
        served = torch.einsum('ae,beh->bah', mask, e)
        physical = mask.amax(dim=0)
        total = torch.einsum('e,beh->bh', physical, e).unsqueeze(1)
        other = total - served
        current = phase.to(dtype=e.dtype, device=e.device).unsqueeze(-1)
        return self.phase_scorer(
            torch.cat((served, other, current), dim=-1)
        ).squeeze(-1)


@Registry.register_model('dqn_graph_lane_max_reward_phase_equivariant')
class DQNGraphLaneMaxRewardPhaseEquivariantAgent(DQNGraphLaneMaxRewardAgent):
    """Strict flat-DQN ablation with paper-aligned local graph aggregation."""

    @staticmethod
    def _graph_parameter_count(node_dim, edge_dim, phase_dim, action_dim,
                               hidden_dim, layers):
        del phase_dim, action_dim  # shared phase scorer has no per-action weights
        node_encoder = (node_dim + 1) * hidden_dim
        edge_encoder = (edge_dim + 1) * hidden_dim
        edge_and_node_updates = layers * (
            7 * hidden_dim * hidden_dim + 4 * hidden_dim
        )
        phase_scorer = (
            2 * hidden_dim * hidden_dim + 3 * hidden_dim + 1
        )
        return (node_encoder + edge_encoder + edge_and_node_updates +
                phase_scorer)

    def _init_action_edge_mask(self):
        source, target = self.graph_edge_index
        forward = np.asarray([
            self.graph_edge_movement[pos] >= 0 and
            self.graph_lanes[source[pos]] in self.graph_incoming_lanes and
            self.graph_lanes[target[pos]] not in self.graph_incoming_lanes
            for pos in range(len(self.graph_edge_movement))
        ], dtype=bool)
        masks = np.zeros(
            (self.action_space.n, len(self.graph_edge_movement)),
            dtype=np.float32,
        )
        for action, movements in enumerate(self.graph_phase_movements):
            masks[action] = forward & np.isin(
                self.graph_edge_movement, list(movements)
            )
        # Some CityFlow roadnets expose an all-red/transition phase as a legal
        # action.  Its served embedding is intentionally zero; the shared
        # scorer still sees all other movements and whether it is current.
        self.graph_action_edge_mask = masks
        self.graph_action_edge_mask_tensor = torch.as_tensor(
            masks, dtype=torch.float32
        )

    def _build_model(self):
        if not hasattr(self, 'graph_edge_index_tensor'):
            self._init_graph_topology()
        if not hasattr(self, 'graph_action_edge_mask_tensor'):
            self._init_action_edge_mask()
        hidden = self._select_hidden_dim()
        return PhaseEquivariantGraphQNet(
            self.node_feature_dim, self.edge_feature_dim, hidden,
            self.graph_layers,
        )

    def _q_values(self, inputs, model, train=False):
        return model(
            inputs['nodes'], inputs['edges'], inputs['phase'],
            self.graph_edge_index_tensor,
            self.graph_action_edge_mask_tensor,
            train=train,
        )

    def get_control_diagnostics(self):
        result = super().get_control_diagnostics()
        result['graph_readout'] = 'shared_phase_equivariant'
        return result
