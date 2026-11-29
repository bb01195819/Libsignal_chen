#!/usr/bin/env python3
"""Evaluate one frozen ML V1--V5 checkpoint without creating a replay."""

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import statistics
import time

import numpy as np
import torch

from traffic_distill.cityflow_evaluate import _load_spec
from traffic_distill.dqn_smoke import runtime_config, sha256, write_json


class LaneMaxMetricTracker:
    """Reproduce LibSignal's DQN Lane-Max evaluation metrics for any policy.

    The distilled policy is not a LibSignal ``Agent``, so it does not expose
    ``get_queue()``, ``get_delay()`` or ``get_reward()``.  This tracker applies
    the same incoming-lane aggregation and saturation-duration reward used by
    ``DQNLaneMaxRewardAgent`` without constructing a second control policy.
    """

    def __init__(self, world):
        self.world = world
        self.spacing = 7.5
        self.full_threshold = 0.85
        self.release_threshold = 0.70
        self.grace_seconds = 30.0
        self.duration_scale = 60.0
        self.penalty_weight = 12.0
        self.penalty_cap = 10.0
        nodes = {node["id"]: node for node in world.roadnet["intersections"]}

        def effective_length(road):
            points = road["points"]
            length = sum(math.hypot(float(b["x"]) - float(a["x"]),
                                    float(b["y"]) - float(a["y"]))
                         for a, b in zip(points, points[1:]))
            for endpoint in ("startIntersection", "endIntersection"):
                node = nodes[road[endpoint]]
                if not node["virtual"]:
                    length -= float(node["width"])
            return max(0.0, length)

        self.lanes = []
        self.capacities = []
        for iid in world.intersection_ids:
            local_lanes, local_capacities = [], []
            for road in world.id2intersection[iid].in_roads:
                capacity = max(1, math.floor(effective_length(road) / self.spacing))
                for lane_index in range(len(road["lanes"])):
                    local_lanes.append(f"{road['id']}_{lane_index}")
                    local_capacities.append(capacity)
            self.lanes.append(local_lanes)
            self.capacities.append(np.asarray(local_capacities, dtype=float))
        world.subscribe(["lane_count", "lane_waiting_count", "lane_delay"])
        self.reset()

    def reset(self):
        self.full_seconds = [np.zeros(len(lanes), dtype=float) for lanes in self.lanes]
        self.saturated = [np.zeros(len(lanes), dtype=bool) for lanes in self.lanes]
        self.last_time = float(self.world.eng.get_current_time())
        self.queue_sum = 0.0
        self.delay_sum = 0.0
        self.reward_sum = 0.0
        self.decisions = 0

    def update(self):
        now = float(self.world.eng.get_current_time())
        elapsed = max(0.0, now - self.last_time)
        self.last_time = now
        counts = self.world.get_info("lane_count")
        waiting = self.world.get_info("lane_waiting_count")
        delays = self.world.get_info("lane_delay")
        decision_queue = decision_delay = decision_reward = 0.0
        for index, lanes in enumerate(self.lanes):
            lane_waiting = np.asarray([waiting[lane] for lane in lanes], dtype=float)
            lane_delay = np.asarray([delays[lane] for lane in lanes], dtype=float)
            occupancy = np.asarray([counts[lane] for lane in lanes], dtype=float) / self.capacities[index]
            saturated = ((occupancy >= self.full_threshold) |
                         (self.saturated[index] & (occupancy >= self.release_threshold)))
            self.saturated[index] = saturated
            self.full_seconds[index] = np.where(
                saturated, self.full_seconds[index] + elapsed, 0.0)
            duration = np.maximum(
                self.full_seconds[index] - self.grace_seconds, 0.0) / self.duration_scale
            penalties = self.penalty_weight * duration * occupancy
            spillback_penalty = min(
                self.penalty_cap, float(np.max(penalties)) if penalties.size else 0.0)
            decision_queue += float(np.sum(lane_waiting))
            decision_delay += float(np.mean(lane_delay))
            decision_reward += -12.0 * float(np.mean(lane_waiting)) - spillback_penalty
        self.queue_sum += decision_queue
        self.delay_sum += decision_delay
        self.reward_sum += decision_reward
        self.decisions += 1

    def result(self):
        count = self.decisions * len(self.lanes)
        return {
            "queue": self.queue_sum / count,
            "delay": self.delay_sum / count,
            "mean_reward": self.reward_sum / self.decisions,
            "metric_definition": "LibSignal DQN Lane-Max Reward decision-step aggregation",
        }


def build_world(spec, output, seed):
    from world.world_cityflow import World

    config = deepcopy(runtime_config(spec, seed))
    config.update(
        saveReplay=False,
        roadnetLogFile="unused_ml_eval_roadnet.json",
        replayLogFile="unused_ml_eval_replay.txt",
    )
    runtime = output / "runtime_cityflow_config.json"
    write_json(runtime, config)
    world = World(str(runtime), thread_num=1)
    if len(world.intersection_ids) != spec["expected_intersections"]:
        raise ValueError("controlled-node count differs from manifest")
    return world, config, runtime


def make_policy(variant, checkpoint, world, action_interval):
    seconds = action_interval * world.interval
    if variant == "v1":
        from traffic_distill.cityflow import CityFlowMovementAdapter
        from traffic_distill.policy import StudentPolicy

        adapter = CityFlowMovementAdapter(world, history_length=4, action_interval_seconds=seconds)
        policy = StudentPolicy.from_checkpoint(checkpoint, adapter, device="cpu")
        return policy, lambda decision: policy.act(world.intersection_ids, decision)
    if variant == "v2":
        from traffic_distill_comm.cityflow import CommunicationAdapter
        from traffic_distill_comm.policy import CommunicationPolicy

        adapter = CommunicationAdapter(world, history_length=4, action_interval_seconds=seconds)
        policy = CommunicationPolicy.from_checkpoint(checkpoint, adapter, device="cpu")
        return policy, policy.act
    if variant == "v3":
        from traffic_distill_comm_plus.cityflow import CommunicationAdapter
        from traffic_distill_comm_plus.policy import CommunicationPolicy

        adapter = CommunicationAdapter(world, history_length=4, action_interval_seconds=seconds)
        policy = CommunicationPolicy.from_checkpoint(checkpoint, adapter, device="cpu")
        return policy, policy.act
    if variant == "v4":
        from traffic_distill_comm_stable.cityflow import CommunicationAdapter
        from traffic_distill_comm_stable.policy import CommunicationPolicy

        adapter = CommunicationAdapter(world, history_length=4, action_interval_seconds=seconds)
        policy = CommunicationPolicy.from_checkpoint(checkpoint, adapter, device="cpu")
        return policy, policy.act
    if variant == "v5":
        from traffic_distill_comm.cityflow import CommunicationAdapter
        from traffic_distill_comm_hybrid.policy import HybridCommunicationPolicy

        adapter = CommunicationAdapter(world, history_length=4, action_interval_seconds=seconds)
        policy = HybridCommunicationPolicy.from_checkpoint(checkpoint, adapter, device="cpu")
        return policy, policy.act
    raise ValueError("unsupported variant: " + variant)


def run(args):
    started = time.perf_counter()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = Path(args.checkpoint).resolve()
    spec = _load_spec(Path(args.manifest).resolve(), args.network)
    world, config, runtime = build_world(spec, output, args.seed)
    lane_max_metrics = LaneMaxMetricTracker(world)
    world.reset()
    lane_max_metrics.reset()
    policy, get_actions = make_policy(args.variant, checkpoint, world, args.action_interval)
    policy.reset()
    queue_samples, active_samples = [], []
    for step in range(0, args.steps, args.action_interval):
        actions = get_actions(step // args.action_interval)
        if set(actions) != set(world.intersection_ids):
            raise RuntimeError("policy omitted a controlled intersection")
        for iid, action in actions.items():
            if not 0 <= int(action) < len(world.id2intersection[iid].phases):
                raise RuntimeError("policy selected an illegal local phase")
        ordered = [int(actions[iid]) for iid in world.intersection_ids]
        for _ in range(args.action_interval):
            world.step(ordered)
        lane_max_metrics.update()
        queue_samples.append(sum(world.eng.get_lane_waiting_vehicle_count().values()))
        active_samples.append(len(world.eng.get_vehicles(include_waiting=True)))
    completed, eligible, completion = world.get_completion_stats()
    metadata = torch.load(checkpoint, map_location="cpu", weights_only=False)
    result = {
        "complete": True,
        "model": "ML " + args.variant.upper(),
        "variant": args.variant,
        "model_variant": metadata.get("model_variant"),
        "checkpoint_epoch": metadata.get("epoch"),
        "checkpoint_update": metadata.get("update"),
        "checkpoint_role": metadata.get("checkpoint_role"),
        "deployment_weights": metadata.get("deployment_weights"),
        "network_id": spec["network_id"],
        "flow_file": config["flowFile"],
        "simulator_seed": args.seed,
        "simulation_steps": args.steps,
        "action_interval_seconds": args.action_interval * world.interval,
        "simulation_time_end": float(world.eng.get_current_time()),
        "average_travel_time_completed_vehicles_seconds": float(world.get_average_travel_time()),
        "completed_vehicles": completed,
        "eligible_demand_vehicles": eligible,
        "completion_rate": completion,
        "active_or_waiting_vehicles_at_end": len(world.eng.get_vehicles(include_waiting=True)),
        "mean_waiting_vehicles_per_decision": statistics.mean(queue_samples),
        "max_waiting_vehicles_at_decision": max(queue_samples),
        "mean_active_or_waiting_vehicles_per_decision": statistics.mean(active_samples),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256(checkpoint),
        "runtime_config": str(runtime),
        "replay_enabled": False,
        "elapsed_seconds": time.perf_counter() - started,
    }
    result.update(lane_max_metrics.result())
    write_json(output / "metrics.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True, choices=("v1", "v2", "v3", "v4", "v5"))
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--network", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=3600)
    parser.add_argument("--action-interval", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not Path(args.checkpoint).is_file():
        parser.error("checkpoint not found: " + args.checkpoint)
    if args.steps < 1 or args.action_interval < 1 or args.steps % args.action_interval:
        parser.error("steps must be divisible by a positive action interval")
    if Path(args.output).exists():
        parser.error("output already exists: " + args.output)
    torch.set_num_threads(1)
    run(args)


if __name__ == "__main__":
    main()
