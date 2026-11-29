#!/usr/bin/env python3
"""No-simulator regression tests for full-state graph lane-max DQN primitives."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.dqn_graph_lane_max_reward import (
    DQNGraphLaneMaxRewardFullStateAgent,
    GraphLaneMaxQNet,
)


class GraphLaneMaxQNetTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.net = GraphLaneMaxQNet(3, 3, 2, 2, hidden_dim=8, layers=2)
        self.nodes = torch.tensor([[[.5, .2, 1.], [.1, 0., 0.]]])
        self.edges = torch.tensor([[[.2, .1, 1.], [.2, .1, 1.], [0., 0., 0.], [0., 0., 0.]]])
        self.phase = torch.tensor([[1., 0.]])
        self.edge_index = torch.tensor([[0, 1, 0, 1], [1, 0, 0, 1]])

    def test_output_shape_and_finite_values(self):
        values = self.net(self.nodes, self.edges, self.phase, self.edge_index)
        self.assertEqual(tuple(values.shape), (1, 2))
        self.assertTrue(torch.isfinite(values).all())

    def test_consistent_reindexing_preserves_q_values(self):
        original = self.net(self.nodes, self.edges, self.phase, self.edge_index)
        # Swap node ids and transform every graph endpoint consistently.
        swapped_nodes = self.nodes[:, [1, 0]]
        swapped_index = torch.tensor([[1, 0, 1, 0], [0, 1, 1, 0]])
        swapped = self.net(swapped_nodes, self.edges, self.phase, swapped_index)
        self.assertTrue(torch.allclose(original, swapped, atol=1e-6))

    def test_empty_traffic_state_is_finite(self):
        values = self.net(torch.zeros_like(self.nodes), torch.zeros_like(self.edges),
                          self.phase, self.edge_index)
        self.assertTrue(np.isfinite(values.detach().numpy()).all())


class GraphTopologyTests(unittest.TestCase):
    def test_cityflow_lane_links_create_bidirectional_edges_and_capacities(self):
        agent = object.__new__(DQNGraphLaneMaxRewardFullStateAgent)
        agent.id, agent.spacing = 'junction', 7.5
        agent.inter = SimpleNamespace(
            in_roads=[{'id': 'in', 'points': [{'x': 0, 'y': 0}, {'x': 30, 'y': 0}],
                       'startIntersection': 'up', 'endIntersection': 'junction', 'lanes': [{}]}],
            startlanes=['in_0'],
            lanelinks_of_roadlink=[[('in_0', 'out_0')]],
            phase_available_roadlinks=[[0]],
        )
        agent.world = SimpleNamespace(roadnet={
            'roads': [
                agent.inter.in_roads[0],
                {'id': 'out', 'points': [{'x': 30, 'y': 0}, {'x': 60, 'y': 0}],
                 'startIntersection': 'junction', 'endIntersection': 'down', 'lanes': [{}]},
            ],
            'intersections': [
                {'id': 'up', 'virtual': True, 'width': 0},
                {'id': 'junction', 'virtual': False, 'width': 10},
                {'id': 'down', 'virtual': True, 'width': 0},
            ],
        })
        agent._init_graph_topology()
        self.assertEqual(agent.graph_lanes, ['in_0', 'out_0'])
        self.assertEqual(agent.graph_edge_index.shape, (2, 4))
        self.assertEqual(agent.graph_edge_movement.tolist(), [0, 0, -1, -1])
        self.assertTrue(np.all(agent.graph_lane_capacity >= 1))

        agent.world.get_info = lambda name: {
            'lane_count': {'in_0': 2, 'out_0': 1},
            'lane_waiting_count': {'in_0': 1, 'out_0': 0},
        }[name]
        agent.node_feature_clip = 2.0
        agent.edge_feature_clip = 2.0
        agent.action_space = SimpleNamespace(n=1)
        state = agent._dynamic_graph_state()
        encoded = agent._network_input([state], [0])
        self.assertTrue(np.isfinite(state['nodes']).all())
        self.assertTrue(np.isfinite(state['edges']).all())
        self.assertTrue(torch.all(encoded['edges'][0, :2, 2] == 1))
        self.assertTrue(torch.all(encoded['edges'][0, 2:, 2] == 0))


if __name__ == '__main__':
    unittest.main(verbosity=2)
