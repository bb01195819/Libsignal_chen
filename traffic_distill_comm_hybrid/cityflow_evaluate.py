"""Evaluate a V5 hybrid actor without loading its critic or DQN teachers."""

import argparse
import json
from pathlib import Path
import statistics
import time
from types import SimpleNamespace

import torch

from traffic_distill.cityflow_evaluate import _build_world, _load_spec
from traffic_distill.dqn_smoke import sha256, write_json
from traffic_distill_comm.cityflow import CommunicationAdapter

from . import MODEL_VARIANT
from .objective import TrafficOutcomeReward, TrafficRewardConfig
from .online_train import (
    _assert_requested_phases_active,
    _incoming_lane_geometry,
    _latest_scheduled_departure,
    _scheduled_demand,
    _traffic_measurements,
)
from .policy import HybridCommunicationPolicy


def _training_horizon_mismatches(metadata, steps, action_interval):
    arguments = metadata.get("training_arguments")
    if not isinstance(arguments, dict):
        return ["checkpoint has no training_arguments horizon provenance"]
    mismatches = []
    training_interval = arguments.get("action_interval")
    decisions = arguments.get("rollout_decisions")
    warmup = arguments.get("warmup", 0)
    if not isinstance(training_interval, int) or not isinstance(decisions, int):
        return ["checkpoint training horizon provenance is incomplete"]
    expected_steps = training_interval * decisions
    if action_interval != training_interval:
        mismatches.append(
            "evaluation action_interval={} but training action_interval={}".format(
                action_interval, training_interval
            )
        )
    if steps != expected_steps:
        mismatches.append(
            "evaluation steps={} but training policy-controlled steps={}".format(
                steps, expected_steps
            )
        )
    if warmup:
        mismatches.append(
            "training used {} teacher-controlled warmup ticks but deployment starts "
            "from tick zero".format(warmup)
        )
    return mismatches


def run_evaluation(checkpoint, spec, output, *, steps, action_interval, seed,
                   allow_horizon_mismatch=False):
    if steps < 1 or action_interval < 1 or steps % action_interval:
        raise ValueError("steps must be divisible by a positive action_interval")
    metadata = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if metadata.get("model_variant") != MODEL_VARIANT:
        raise ValueError("expected a {} checkpoint".format(MODEL_VARIANT))
    horizon_mismatches = _training_horizon_mismatches(
        metadata, steps, action_interval
    )
    if horizon_mismatches and not allow_horizon_mismatch:
        raise ValueError(
            "training/evaluation horizon mismatch: "
            + "; ".join(horizon_mismatches)
            + "; pass --allow-horizon-mismatch only for an explicitly labeled "
            "diagnostic"
        )
    started = time.perf_counter()
    world, config, runtime, replay, roadnet_log, replay_engine_path = _build_world(
        spec, output, seed
    )
    world.reset()
    world.eng.set_save_replay(True)
    world.eng.set_replay_file(replay_engine_path)
    adapter = CommunicationAdapter(
        world, history_length=4,
        action_interval_seconds=action_interval * world.interval,
    )
    decision_interval_seconds = action_interval * world.interval
    clearance_seconds = max(
        float(intersection.yellow_phase_time)
        for intersection in world.intersections
    )
    if decision_interval_seconds <= clearance_seconds:
        raise ValueError(
            "evaluation action interval {:.3f}s must exceed the largest "
            "{:.3f}s yellow/clearance time".format(
                decision_interval_seconds, clearance_seconds
            )
        )
    training_arguments = metadata.get("training_arguments", {})
    latest_departure = _latest_scheduled_departure(world.flow_specs)
    last_simulated_tick = steps * world.interval - world.interval
    demand_horizon_complete = latest_departure <= last_simulated_tick + 1e-9
    training_partial_horizon = bool(
        training_arguments.get("allow_partial_demand_horizon", False)
    )
    if not demand_horizon_complete:
        demand_message = (
            "evaluation horizon ends at tick {:.3f} but scheduled demand "
            "continues through {:.3f}".format(
                last_simulated_tick, latest_departure
            )
        )
        horizon_mismatches.append(demand_message)
        # A checkpoint produced with the explicit partial-horizon training flag
        # may be evaluated on that same diagnostic task without a second opt-in.
        if not training_partial_horizon and not allow_horizon_mismatch:
            raise ValueError(
                demand_message
                + "; extend --steps or explicitly pass --allow-horizon-mismatch"
            )
    incoming_lanes, incoming_storage = _incoming_lane_geometry(adapter)
    demand = _scheduled_demand(
        world.flow_specs, steps * world.interval, world.interval
    )
    reward_config = TrafficRewardConfig(
        eligible_demand_normalizer=float(demand),
        queue_normalizer=float(sum(incoming_storage.values())),
        spillback_normalizer=float(len(incoming_lanes)),
        starvation_normalizer=float(len(adapter.intersection_ids)),
        decision_interval_seconds=float(decision_interval_seconds),
        backlog_weight=float(training_arguments.get("backlog_weight", 1.0)),
        queue_weight=float(training_arguments.get("queue_weight", 0.1)),
        spillback_weight=float(training_arguments.get("spillback_weight", 0.5)),
        starvation_weight=float(training_arguments.get("starvation_weight", 0.0)),
        terminal_unfinished_weight=float(
            training_arguments.get("terminal_unfinished_weight", 10.0)
        ),
    )
    reward_tracker = TrafficOutcomeReward(reward_config)
    measurement_context = SimpleNamespace(
        world=world,
        adapter=adapter,
        incoming_lanes=incoming_lanes,
        incoming_storage=incoming_storage,
    )
    spillback_threshold = float(
        training_arguments.get("spillback_threshold", 0.9)
    )
    policy = HybridCommunicationPolicy.from_checkpoint(checkpoint, adapter, device="cpu")
    policy.reset()
    controlled_queue_samples = []
    all_lane_queue_samples = []
    active_samples, backlog_samples, spillback_samples = [], [], []
    censored_tts_seconds = 0.0
    for step in range(0, steps, action_interval):
        actions = policy.act(step // action_interval)
        if set(actions) != set(world.intersection_ids):
            raise RuntimeError("hybrid actor omitted a controlled intersection")
        for iid, action in actions.items():
            if not 0 <= action < len(world.id2intersection[iid].phases):
                raise RuntimeError("hybrid actor selected an illegal phase")
        for _ in range(action_interval):
            world.step([actions[iid] for iid in world.intersection_ids])
        _assert_requested_phases_active(world, actions)
        measurement = _traffic_measurements(
            measurement_context, spillback_threshold
        )
        terminal = step + action_interval == steps
        reward_tracker.step(**measurement, terminal=terminal)
        controlled_queue_samples.append(measurement["queue"])
        all_lane_queue_samples.append(
            sum(world.eng.get_lane_waiting_vehicle_count().values())
        )
        spillback_samples.append(measurement["spillback"])
        active_samples.append(len(world.eng.get_vehicles(include_waiting=True)))
        backlog = measurement["eligible"] - measurement["completed"]
        backlog_samples.append(backlog)
        censored_tts_seconds += backlog * decision_interval_seconds
    completed, eligible, rate = world.get_completion_stats()
    active = len(world.eng.get_vehicles(include_waiting=True))
    result = {
        "complete": True,
        "network_id": spec["network_id"],
        "controller": "traffic_distill_comm_hybrid",
        "model_variant": MODEL_VARIANT,
        "training_update": metadata.get("update"),
        "policy_version": metadata.get("policy_version"),
        "checkpoint_role": metadata.get("checkpoint_role"),
        "flow_file": config["flowFile"],
        "simulator_seed": seed,
        "student_checkpoint": str(Path(checkpoint).resolve()),
        "student_checkpoint_sha256": sha256(checkpoint),
        "simulation_steps": steps,
        "action_interval_seconds": action_interval * world.interval,
        "simulation_time_end": float(world.eng.get_current_time()),
        "training_evaluation_horizon_mismatches": horizon_mismatches,
        "horizon_mismatch_explicitly_allowed": bool(allow_horizon_mismatch),
        "training_partial_demand_horizon": training_partial_horizon,
        "demand_horizon_complete": demand_horizon_complete,
        "average_travel_time_completed_vehicles_seconds": float(world.get_average_travel_time()),
        "completed_vehicles": completed,
        "eligible_demand_vehicles": eligible,
        "completion_rate": rate,
        "active_or_waiting_vehicles_at_end": active,
        "mean_scheduled_unfinished_vehicles_per_decision": statistics.mean(backlog_samples),
        "censored_total_time_spent_seconds": censored_tts_seconds,
        # Preserve the established all-lane queue metric while exposing the
        # controlled-incoming subset used by V5 reward shaping separately.
        "mean_waiting_vehicles_per_decision": statistics.mean(all_lane_queue_samples),
        "max_waiting_vehicles_at_decision": max(all_lane_queue_samples),
        "mean_controlled_incoming_waiting_vehicles_per_decision": statistics.mean(
            controlled_queue_samples
        ),
        "max_controlled_incoming_waiting_vehicles_at_decision": max(
            controlled_queue_samples
        ),
        "mean_spillback_lanes_per_decision": statistics.mean(spillback_samples),
        "max_spillback_lanes_at_decision": max(spillback_samples),
        "mean_active_or_waiting_vehicles_per_decision": statistics.mean(active_samples),
        "traffic_objective": reward_tracker.summary(),
        "replay": str(replay),
        "roadnet_log": str(roadnet_log),
        "runtime_config": str(runtime),
        "elapsed_seconds": time.perf_counter() - started,
        "interpretation": [
            "The deployment actor is deterministic and does not load a DQN teacher or critic.",
            "Average travel time covers completed vehicles only and must be read with completion/backlog.",
            "Completion uses scheduled eligible demand and CityFlow include_waiting semantics.",
            "Training/evaluation horizon and action interval were checked from checkpoint provenance.",
        ],
    }
    if not replay.is_file() or replay.stat().st_size == 0 or not roadnet_log.is_file():
        raise RuntimeError("CityFlow did not produce both requested replay artifacts")
    write_json(output / "metrics.json", result)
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
    parser.add_argument(
        "--allow-horizon-mismatch", action="store_true",
        help="permit a clearly recorded diagnostic with a different horizon",
    )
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
        allow_horizon_mismatch=args.allow_horizon_mismatch,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return result


if __name__ == "__main__":
    main()
