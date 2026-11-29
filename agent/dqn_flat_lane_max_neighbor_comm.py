"""Flat Lane-Max DQN augmented with one-hop neighbor summaries.

The original local incoming-lane counts and phase one-hot remain unchanged.
Communication contributes only eight permutation-invariant scalar features:
mean/max normalized occupancy and queue for upstream and downstream controlled
junctions. There is no graph neural network and every junction keeps its own
DQN, optimizer and replay buffer.
"""

import math

import numpy as np
import torch.optim as optim

from common.registry import Registry
from common.traffic_observation import PHASE_CHANNELS, phase_inputs
from generator import LaneVehicleGenerator, IntersectionPhaseGenerator
from .dqn_lane_max_reward import DQNLaneMaxRewardAgent


def aggregate_neighbor_stats(per_neighbor):
    """Aggregate [occupancy, queue] rows into mean/max flat features."""
    values = np.asarray(per_neighbor, dtype=np.float32)
    if values.size == 0:
        return np.zeros(4, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError("neighbor statistics must have shape [neighbors, 2]")
    return np.asarray(
        [values[:, 0].mean(), values[:, 0].max(),
         values[:, 1].mean(), values[:, 1].max()],
        dtype=np.float32,
    )


@Registry.register_model("dqn_flat_lane_max_neighbor_comm")
class DQNFlatLaneMaxNeighborCommAgent(DQNLaneMaxRewardAgent):
    """Independent flat DQN receiving synchronized one-hop neighbor context."""

    context_length = 8

    def __init__(self, world, rank):
        super().__init__(world, rank)
        p = Registry.mapping["model_mapping"]["setting"].param
        self.comm_feature_clip = float(p.get("comm_feature_clip", 2.0))
        self.pilot_features = p.get("pilot_features")
        if self.comm_feature_clip <= 0:
            raise ValueError("comm_feature_clip must be positive")

        # DQNAgent includes phase features in ob_length, although get_ob only
        # returns lane counts. Insert context before its phase one-hot append.
        self.local_ob_length = self.ob_generator.ob_length
        self.ob_length += self.context_length
        if self.pilot_features is not None:
            self.ob_length += self.action_space.n * PHASE_CHANNELS
        self._init_neighbor_context()

        # Rebuild this new agent after extending the flat input width.
        self.model = self._build_model()
        self.target_model = self._build_model()
        self.update_target_network()
        self.optimizer = optim.RMSprop(
            self.model.parameters(), lr=self.learning_rate,
            alpha=0.9, centered=False, eps=1e-7,
        )

    @staticmethod
    def _effective_road_length(road, nodes):
        points = road["points"]
        length = sum(
            math.hypot(float(b["x"]) - float(a["x"]),
                       float(b["y"]) - float(a["y"]))
            for a, b in zip(points, points[1:])
        )
        for endpoint in ("startIntersection", "endIntersection"):
            node = nodes[road[endpoint]]
            if not node["virtual"]:
                length -= float(node["width"])
        return max(0.0, length)

    def _init_neighbor_context(self):
        controlled = set(self.world.intersection_ids)
        nodes = {node["id"]: node for node in self.world.roadnet["intersections"]}
        self.context_lanes = {}
        self.context_capacities = {}
        for iid in controlled:
            inter = self.world.id2intersection[iid]
            lanes, capacities = [], []
            for road in inter.in_roads:
                if not isinstance(road, dict):
                    raise ValueError(
                        "dqn_flat_lane_max_neighbor_comm supports CityFlow only"
                    )
                capacity = max(
                    1, math.floor(self._effective_road_length(road, nodes) / self.spacing)
                )
                for lane_index in range(len(road["lanes"])):
                    lanes.append(f"{road['id']}_{lane_index}")
                    capacities.append(capacity)
            self.context_lanes[iid] = lanes
            self.context_capacities[iid] = np.asarray(capacities, dtype=np.float32)

        upstream = {
            road["startIntersection"] for road in self.inter.in_roads
            if isinstance(road, dict) and road["startIntersection"] in controlled
        }
        downstream = {
            road["endIntersection"] for road in self.inter.out_roads
            if isinstance(road, dict) and road["endIntersection"] in controlled
        }
        upstream.discard(self.id)
        downstream.discard(self.id)
        self.upstream_neighbors = tuple(sorted(upstream))
        self.downstream_neighbors = tuple(sorted(downstream))

    def reset(self):
        # DQNAgent.reset validates its local-only width, so rebind equivalent
        # generators here and validate the unaugmented portion directly.
        inter = self.world.id2intersection[self.id]
        self.inter = inter
        self.ob_generator = LaneVehicleGenerator(
            self.world, inter, ["lane_count"], in_only=True, average=None
        )
        self.phase_generator = IntersectionPhaseGenerator(
            self.world, inter, ["phase"], targets=["cur_phase"], negative=False
        )
        self.reward_generator = LaneVehicleGenerator(
            self.world, inter, ["lane_waiting_count"],
            in_only=True, average="all", negative=True,
        )
        if self.ob_generator.ob_length != self.local_ob_length:
            raise ValueError(
                f"Local lane observation width changed at {self.id}: "
                f"expected {self.local_ob_length}, got {self.ob_generator.ob_length}"
            )
        self.queue = LaneVehicleGenerator(
            self.world, inter, ["lane_waiting_count"], in_only=True, negative=False
        )
        self.delay = LaneVehicleGenerator(
            self.world, inter, ["lane_delay"],
            in_only=True, average="all", negative=False,
        )
        self._init_neighbor_context()
        self._clear_lane_state()

    def _neighbor_group_stats(self, neighbors, counts, waiting):
        rows = []
        for iid in neighbors:
            lanes = self.context_lanes[iid]
            capacities = self.context_capacities[iid]
            if not lanes:
                rows.append((0.0, 0.0))
                continue
            occupancy = np.asarray(
                [counts.get(lane, 0.0) for lane in lanes], dtype=np.float32
            ) / capacities
            queue = np.asarray(
                [waiting.get(lane, 0.0) for lane in lanes], dtype=np.float32
            ) / capacities
            rows.append((
                float(np.clip(occupancy.mean(), 0.0, self.comm_feature_clip)),
                float(np.clip(queue.mean(), 0.0, self.comm_feature_clip)),
            ))
        return aggregate_neighbor_stats(rows)

    def get_ob(self):
        local = self.ob_generator.generate().astype(np.float32, copy=False)
        counts = self.world.get_info("lane_count")
        waiting = self.world.get_info("lane_waiting_count")
        upstream = self._neighbor_group_stats(
            self.upstream_neighbors, counts, waiting
        )
        downstream = self._neighbor_group_stats(
            self.downstream_neighbors, counts, waiting
        )
        values = [local, upstream, downstream]
        if self.pilot_features is not None:
            values.append(phase_inputs(self.world, self.inter, self.pilot_features))
        return np.asarray([np.concatenate(values)], dtype=np.float32)

    def get_control_diagnostics(self):
        diagnostics = super().get_control_diagnostics()
        diagnostics.update({
            "communication": "flat_one_hop_neighbor_summary",
            "upstream_neighbors": list(self.upstream_neighbors),
            "downstream_neighbors": list(self.downstream_neighbors),
            "communication_features": self.context_length,
        })
        return diagnostics

