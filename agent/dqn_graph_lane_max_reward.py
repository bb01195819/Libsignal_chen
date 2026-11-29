"""Graph-encoded lane-max-reward DQN for CityFlow.

This agent keeps the reward, action space and independent-DQN learning loop of
``dqn_lane_max_reward``.  It replaces only the flat lane-count encoder with a
small edge-aware, permutation-invariant message-passing network.  The graph is
local to one signal: lane nodes are connected by legal CityFlow lane links.
"""
import math
import random

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_

from common.registry import Registry
from .dqn_lane_max_reward import DQNLaneMaxRewardAgent


class GraphLaneMaxQNet(nn.Module):
    """Shared edge/node updates followed by a permutation-invariant readout."""

    def __init__(self, node_dim, edge_dim, phase_dim, action_dim, hidden_dim, layers):
        super().__init__()
        self.node_encoder = nn.Sequential(nn.Linear(node_dim, hidden_dim), nn.ReLU())
        self.edge_updates = nn.ModuleList()
        self.node_updates = nn.ModuleList()
        for _ in range(layers):
            self.edge_updates.append(nn.Sequential(
                nn.Linear(2 * hidden_dim + edge_dim, hidden_dim), nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            ))
            self.node_updates.append(nn.Sequential(
                nn.Linear(2 * hidden_dim, hidden_dim), nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            ))
        self.q_head = nn.Sequential(
            nn.Linear(hidden_dim + phase_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, nodes, edges, phase, edge_index, train=True):
        # nodes: [batch, lanes, node_features]; edges: [batch, links, edge_features]
        # edge_index is a fixed [2, links] tensor for this intersection.
        if not train:
            with torch.no_grad():
                return self._forward(nodes, edges, phase, edge_index)
        return self._forward(nodes, edges, phase, edge_index)

    def _forward(self, nodes, edges, phase, edge_index):
        h = self.node_encoder(nodes)
        source, target = edge_index[0], edge_index[1]
        for edge_update, node_update in zip(self.edge_updates, self.node_updates):
            messages = edge_update(torch.cat((h[:, source], h[:, target], edges), dim=-1))
            aggregated = torch.zeros_like(h)
            aggregated.index_add_(1, target, messages)
            h = node_update(torch.cat((h, aggregated), dim=-1))
        return self.q_head(torch.cat((h.mean(dim=1), phase), dim=1))


@Registry.register_model('dqn_graph_lane_max_reward_full_state')
class DQNGraphLaneMaxRewardFullStateAgent(DQNLaneMaxRewardAgent):
    """Lane-max DQN with a local lane/movement graph state encoder.

    CityFlow only: the roadnet supplies the lane-link topology and physical
    road lengths used to normalise counts.  The topology is static across
    episodes; replay records only dynamic node/edge features and phase.
    """

    node_feature_dim = 3  # occupancy, waiting queue, is-incoming
    edge_feature_dim = 3  # movement demand, downstream occupancy, phase serves

    def __init__(self, world, rank):
        p = Registry.mapping['model_mapping']['setting'].param
        self.graph_hidden_dim = int(p.get('graph_hidden_dim', 64))
        self.graph_layers = int(p.get('graph_message_passing_layers', 2))
        self.node_feature_clip = float(p.get('graph_node_feature_clip', 2.0))
        self.edge_feature_clip = float(p.get('graph_edge_feature_clip', 2.0))
        if self.graph_hidden_dim <= 0 or self.graph_layers <= 0:
            raise ValueError('Graph hidden dimension and message-passing layers must be positive')
        if self.node_feature_clip <= 0 or self.edge_feature_clip <= 0:
            raise ValueError('Graph feature clips must be positive')
        super().__init__(world, rank)

    @staticmethod
    def _polyline_length(road):
        return sum(math.hypot(b['x'] - a['x'], b['y'] - a['y'])
                   for a, b in zip(road['points'], road['points'][1:]))

    def _effective_length(self, road, intersections):
        length = self._polyline_length(road)
        for endpoint in ('startIntersection', 'endIntersection'):
            intersection = intersections[road[endpoint]]
            if not intersection['virtual']:
                length -= intersection['width']
        return max(0.0, length)

    def _init_graph_topology(self):
        if not all(isinstance(road, dict) for road in self.inter.in_roads):
            raise ValueError('dqn_graph_lane_max_reward_full_state currently supports CityFlow only')
        roadnet = self.world.roadnet
        roads = {road['id']: road for road in roadnet['roads']}
        intersections = {item['id']: item for item in roadnet['intersections']}
        # The parent lane-max reward agent validates and owns this setting.
        spacing = float(self.spacing)
        if spacing <= 0:
            raise ValueError('spillback_vehicle_spacing must be positive')

        lane_links = []
        movement_for_link = []
        for movement, links in enumerate(self.inter.lanelinks_of_roadlink):
            for source, target in links:
                lane_links.append((source, target))
                movement_for_link.append(movement)
        if not lane_links:
            raise ValueError(f'Intersection {self.id} has no CityFlow lane links')

        self.graph_lanes = sorted({lane for pair in lane_links for lane in pair})
        self.graph_lane_index = {lane: idx for idx, lane in enumerate(self.graph_lanes)}
        self.graph_incoming_lanes = set(self.inter.startlanes)
        self.graph_lane_capacity = np.asarray([
            max(1, math.floor(self._effective_length(
                roads[lane.rsplit('_', 1)[0]], intersections
            ) / spacing))
            for lane in self.graph_lanes
        ], dtype=np.float32)

        # Both directions carry the same movement state.  Self loops provide a
        # stable identity path with zero movement features.
        directed = []
        for (source, target), movement in zip(lane_links, movement_for_link):
            source_idx = self.graph_lane_index[source]
            target_idx = self.graph_lane_index[target]
            directed.append((source_idx, target_idx, movement))
            directed.append((target_idx, source_idx, movement))
        directed.extend((idx, idx, -1) for idx in range(len(self.graph_lanes)))
        self.graph_edge_index = np.asarray([(source, target) for source, target, _ in directed], dtype=np.int64).T
        self.graph_edge_movement = np.asarray([movement for _, _, movement in directed], dtype=np.int64)
        self.graph_edge_index_tensor = torch.as_tensor(self.graph_edge_index, dtype=torch.long)

        self.graph_movement_in_lanes = []
        self.graph_movement_out_lanes = []
        for links in self.inter.lanelinks_of_roadlink:
            self.graph_movement_in_lanes.append(tuple(sorted({source for source, _ in links})))
            self.graph_movement_out_lanes.append(tuple(sorted({target for _, target in links})))
        self.graph_phase_movements = [set(items) for items in self.inter.phase_available_roadlinks]

    def _build_model(self):
        # DQNAgent invokes this method while its constructor has already set
        # ``self.inter`` and ``self.action_space``.
        if not hasattr(self, 'graph_edge_index_tensor'):
            self._init_graph_topology()
        return GraphLaneMaxQNet(
            self.node_feature_dim, self.edge_feature_dim, self.action_space.n,
            self.action_space.n, self.graph_hidden_dim, self.graph_layers,
        )

    def reset(self):
        super().reset()
        # CityFlow keeps roadnet topology stable.  Fail loudly if a caller
        # swaps to an incompatible network under a loaded checkpoint.
        if set(self.graph_lanes) != set(self.inter.startlanes) | set(
                lane for links in self.inter.lanelinks_of_roadlink for _, lane in links):
            raise ValueError(f'Graph topology changed at intersection {self.id}; checkpoint is incompatible')

    def _dynamic_graph_state(self):
        counts = self.world.get_info('lane_count')
        waiting = self.world.get_info('lane_waiting_count')
        occupancy = np.asarray([counts.get(lane, 0.0) for lane in self.graph_lanes], dtype=np.float32)
        queue = np.asarray([waiting.get(lane, 0.0) for lane in self.graph_lanes], dtype=np.float32)
        occupancy = np.clip(occupancy / self.graph_lane_capacity, 0, self.node_feature_clip)
        queue = np.clip(queue / self.graph_lane_capacity, 0, self.node_feature_clip)
        incoming = np.asarray([lane in self.graph_incoming_lanes for lane in self.graph_lanes], dtype=np.float32)
        nodes = np.stack((occupancy, queue, incoming), axis=1).astype(np.float32)

        demand, downstream = [], []
        for in_lanes, out_lanes in zip(self.graph_movement_in_lanes, self.graph_movement_out_lanes):
            demand.append(sum(waiting.get(lane, 0.0) / self.graph_lane_capacity[
                self.graph_lane_index[lane]
            ] for lane in in_lanes))
            downstream.append(max((counts.get(lane, 0.0) / self.graph_lane_capacity[
                self.graph_lane_index[lane]
            ] for lane in out_lanes), default=0.0))
        edge_values = np.zeros((len(self.graph_edge_movement), 2), dtype=np.float32)
        for edge_pos, movement in enumerate(self.graph_edge_movement):
            if movement >= 0:
                edge_values[edge_pos] = (demand[movement], downstream[movement])
        edge_values = np.clip(edge_values, 0, self.edge_feature_clip)
        return {'nodes': nodes, 'edges': edge_values}

    def get_ob(self):
        return self._dynamic_graph_state()

    def _phase_one_hot(self, phases):
        phase_index = np.asarray(phases, dtype=np.int64).reshape(-1)
        phase_index = np.clip(phase_index, 0, self.action_space.n - 1)
        result = np.zeros((len(phase_index), self.action_space.n), dtype=np.float32)
        result[np.arange(len(phase_index)), phase_index] = 1.0
        return result

    def _network_input(self, observations, phases):
        nodes = np.stack([item['nodes'] for item in observations]).astype(np.float32)
        raw_edges = np.stack([item['edges'] for item in observations]).astype(np.float32)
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
            'edges': torch.as_tensor(np.concatenate((raw_edges, served), axis=2), dtype=torch.float32),
            'phase': torch.as_tensor(phase, dtype=torch.float32),
        }

    def _q_values(self, inputs, model, train=False):
        return model(
            inputs['nodes'], inputs['edges'], inputs['phase'],
            self.graph_edge_index_tensor, train=train,
        )

    def get_action(self, ob, phase, test=False):
        if not test and np.random.rand() <= self.epsilon:
            return self.sample()
        inputs = self._network_input([ob], phase)
        values = self._q_values(inputs, self.model, train=False)
        return np.asarray([int(torch.argmax(values, dim=1).item())])

    def _batchwise(self, samples):
        observations = [item[1][0] for item in samples]
        next_observations = [item[1][4] for item in samples]
        state = self._network_input(observations, [item[1][1] for item in samples])
        next_state = self._network_input(next_observations, [item[1][5] for item in samples])
        rewards = torch.as_tensor(np.asarray([item[1][3] for item in samples], dtype=np.float32))
        actions = torch.as_tensor(np.asarray([
            int(np.asarray(item[1][2]).reshape(-1)[0]) for item in samples
        ], dtype=np.int64))
        return state, next_state, rewards, actions

    def train(self):
        samples = random.sample(self.replay_buffer, self.batch_size)
        state, next_state, rewards, actions = self._batchwise(samples)
        with torch.no_grad():
            target = rewards + self.gamma * self._q_values(
                next_state, self.target_model, train=False
            ).max(dim=1).values
        predicted = self._q_values(state, self.model, train=True).gather(1, actions[:, None]).squeeze(1)
        loss = F.mse_loss(predicted, target)
        self.optimizer.zero_grad()
        loss.backward()
        clip_grad_norm_(self.model.parameters(), self.grad_clip)
        self.optimizer.step()
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        return loss.detach().cpu().numpy()
