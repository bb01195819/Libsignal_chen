"""Evaluate an EMA stable-communication checkpoint and save CityFlow replay."""

import argparse
import json
from pathlib import Path
import statistics
import time

import torch

from traffic_distill.cityflow_evaluate import _build_world, _load_spec
from traffic_distill.dqn_smoke import sha256, write_json

from . import MODEL_VARIANT
from .cityflow import CommunicationAdapter
from .policy import CommunicationPolicy


def run_evaluation(checkpoint, spec, output, *, steps, action_interval, seed):
    if steps < 1 or action_interval < 1 or steps % action_interval:
        raise ValueError("steps must be divisible by a positive action_interval")
    metadata = torch.load(checkpoint, map_location="cpu")
    if metadata.get("model_variant") != MODEL_VARIANT:
        raise ValueError("expected a {} checkpoint".format(MODEL_VARIANT))
    started = time.perf_counter()
    world, config, runtime, replay, roadnet_log, replay_engine_path = _build_world(spec, output, seed)
    world.reset()
    world.eng.set_save_replay(True)
    world.eng.set_replay_file(replay_engine_path)
    adapter = CommunicationAdapter(
        world, history_length=4, action_interval_seconds=action_interval * world.interval
    )
    policy = CommunicationPolicy.from_checkpoint(checkpoint, adapter, device="cpu")
    policy.reset()
    queue_samples, active_samples = [], []
    for step in range(0, steps, action_interval):
        actions = policy.act(step // action_interval)
        if set(actions) != set(world.intersection_ids):
            raise RuntimeError("stable communication student omitted a controlled intersection")
        for iid, action in actions.items():
            if not 0 <= action < len(world.id2intersection[iid].phases):
                raise RuntimeError("stable communication student selected an illegal phase")
        for _ in range(action_interval):
            world.step([actions[iid] for iid in world.intersection_ids])
        queue_samples.append(sum(world.eng.get_lane_waiting_vehicle_count().values()))
        active_samples.append(len(world.eng.get_vehicles(include_waiting=True)))
    completed, eligible, rate = world.get_completion_stats()
    result = {
        "complete": True,
        "network_id": spec["network_id"],
        "controller": "traffic_distill_comm_stable",
        "model_variant": metadata.get("model_variant", MODEL_VARIANT),
        "checkpoint_epoch": metadata.get("epoch"),
        "deployment_weights": metadata.get("deployment_weights", "unknown"),
        "flow_file": config["flowFile"],
        "simulator_seed": seed,
        "student_checkpoint": str(Path(checkpoint).resolve()),
        "student_checkpoint_sha256": sha256(checkpoint),
        "simulation_steps": steps,
        "action_interval_seconds": action_interval * world.interval,
        "simulation_time_end": float(world.eng.get_current_time()),
        "average_travel_time_completed_vehicles_seconds": float(world.get_average_travel_time()),
        "completed_vehicles": completed,
        "eligible_demand_vehicles": eligible,
        "completion_rate": rate,
        "active_or_waiting_vehicles_at_end": len(world.eng.get_vehicles(include_waiting=True)),
        "mean_waiting_vehicles_per_decision": statistics.mean(queue_samples),
        "max_waiting_vehicles_at_decision": max(queue_samples),
        "mean_active_or_waiting_vehicles_per_decision": statistics.mean(active_samples),
        "replay": str(replay),
        "roadnet_log": str(roadnet_log),
        "runtime_config": str(runtime),
        "elapsed_seconds": time.perf_counter() - started,
        "interpretation": [
            "Average travel time covers completed vehicles reported by CityFlow.",
            "Completion rate uses demand scheduled by the terminal tick.",
            "Checkpoint epoch and EMA/raw status are read dynamically from the checkpoint.",
        ],
    }
    write_json(output / "metrics.json", result)
    if not replay.is_file() or replay.stat().st_size == 0 or not roadnet_log.is_file():
        raise RuntimeError("CityFlow did not produce both requested replay artifacts")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", default="traffic_distill/dqn_smoke_manifest.json")
    parser.add_argument("--network", default="xuancheng")
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=3600)
    parser.add_argument("--action-interval", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2)
    args = parser.parse_args(argv)
    checkpoint = Path(args.checkpoint).resolve()
    if not checkpoint.is_file():
        parser.error("checkpoint not found: " + str(checkpoint))
    output = Path(args.output).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("refusing to overwrite nonempty output: " + str(output))
    output.mkdir(parents=True, exist_ok=True)
    spec = _load_spec(Path(args.manifest).resolve(), args.network)
    result = run_evaluation(
        checkpoint, spec, output, steps=args.steps,
        action_interval=args.action_interval, seed=args.seed,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return result


if __name__ == "__main__":
    main()
