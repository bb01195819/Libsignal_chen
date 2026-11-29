"""Evaluate one trained local student in CityFlow and save a replay.

The default is hz4x4 because it is a compact full-hour sanity evaluation. It
does not load or execute a DQN teacher.  Completion rate is completed / demand
scheduled by the terminal simulation tick; average travel time is CityFlow's
value for completed vehicles.  Remaining vehicles are reported separately.
"""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import statistics
import time
from types import SimpleNamespace

from .cityflow import CityFlowMovementAdapter
from .dqn_smoke import runtime_config, sha256, write_json
from .policy import StudentPolicy


def _load_spec(manifest, network):
    payload = json.loads(Path(manifest).read_text(encoding="utf-8"))
    candidates = [item for item in payload["networks"] if item["network_id"] == network]
    if len(candidates) != 1:
        raise ValueError("network must occur exactly once in the manifest: " + network)
    return candidates[0]


def _build_world(spec, output, seed):
    from world.world_cityflow import World

    config = deepcopy(runtime_config(spec, seed))
    replay = output / "replay.txt"
    roadnet_log = output / "roadnet.json"
    # CityFlow resolves these two fields below config["dir"], whereas the
    # Python replay setter resolves its argument from the process directory.
    # Supplying absolute names to the JSON fields makes CityFlow prepend
    # config["dir"] to an already absolute path and it silently fails to
    # create the roadnet log.
    data_dir = Path(config["dir"]).resolve()
    try:
        roadnet_config_path = str(roadnet_log.resolve().relative_to(data_dir))
        replay_config_path = str(replay.resolve().relative_to(data_dir))
    except ValueError as exc:
        raise ValueError(
            "evaluation output must be inside the CityFlow data directory"
        ) from exc
    config.update(
        saveReplay=True,
        roadnetLogFile=roadnet_config_path,
        replayLogFile=replay_config_path,
    )
    runtime = output / "runtime_cityflow_config.json"
    write_json(runtime, config)
    world = World(str(runtime), thread_num=1)
    if len(world.intersection_ids) != spec["expected_intersections"]:
        raise ValueError("controlled-node count differs from manifest")
    # The native LibSignal trainer passes the path relative to config["dir"]
    # into set_replay_file(), so retain that convention here.
    return world, config, runtime, replay, roadnet_log, replay_config_path


def _make_controller(controller, world, spec, checkpoint, adapter):
    """Return one deterministic legal-action function for every junction."""
    if controller == "student":
        policy = StudentPolicy.from_checkpoint(checkpoint, adapter, device="cpu")
        policy.reset()
        return lambda decision: policy.act(world.intersection_ids, decision)
    if controller == "dqn":
        from .dqn_smoke import greedy_actions, load_teachers

        agents, _ = load_teachers(world, spec)
        return lambda decision: greedy_actions(agents)
    if controller in {"fixedtime", "maxpressure"}:
        from common.registry import Registry
        from agent.fixedtime import FixedTimeAgent
        from agent.maxpressure import MaxPressureAgent

        params = {"t_fixed": 30} if controller == "fixedtime" else {"t_min": 10}
        Registry.mapping["model_mapping"]["setting"] = SimpleNamespace(param=params)
        agent_type = FixedTimeAgent if controller == "fixedtime" else MaxPressureAgent
        agents = [agent_type(world, rank) for rank in range(len(world.intersection_ids))]
        for agent in agents:
            agent.reset()
        return lambda decision: {
            agent.inter_obj.id: int(agent.get_action(agent.get_ob(), agent.get_phase(), test=True))
            for agent in agents
        }
    raise ValueError("unsupported controller: " + controller)


def run_evaluation(checkpoint, spec, output, *, controller, steps, action_interval, seed):
    if steps < 1 or action_interval < 1 or steps % action_interval:
        raise ValueError("steps and action_interval must be positive, and steps must divide action_interval")
    started = time.perf_counter()
    world, config, runtime, replay, roadnet_log, replay_engine_path = _build_world(spec, output, seed)
    # Native LibSignal agents subscribe to World information during construction;
    # construct them before reset so reset populates every subscribed feature.
    get_actions = None
    if controller != "student":
        get_actions = _make_controller(controller, world, spec, checkpoint, None)
    world.reset()
    # CityFlow reset clears engine replay state.  Enable it afterwards, as
    # LibSignal's native test loop does, so every following simulator step is
    # recorded.
    world.eng.set_save_replay(True)
    world.eng.set_replay_file(replay_engine_path)
    adapter = CityFlowMovementAdapter(world, history_length=4,
                                     action_interval_seconds=action_interval * world.interval)
    if controller == "student":
        get_actions = _make_controller(controller, world, spec, checkpoint, adapter)
    queue_samples, active_samples = [], []
    for step in range(0, steps, action_interval):
        actions = get_actions(step // action_interval)
        if set(actions) != set(world.intersection_ids):
            raise RuntimeError("student did not act for every controlled intersection")
        for iid, action in actions.items():
            if not 0 <= action < len(world.id2intersection[iid].phases):
                raise RuntimeError("student selected an illegal local action")
        for _ in range(action_interval):
            world.step([actions[iid] for iid in world.intersection_ids])
        queue_samples.append(sum(world.eng.get_lane_waiting_vehicle_count().values()))
        active_samples.append(len(world.eng.get_vehicles(include_waiting=True)))
    completed, eligible, rate = world.get_completion_stats()
    active = len(world.eng.get_vehicles(include_waiting=True))
    result = {
        "complete": True,
        "network_id": spec["network_id"],
        "controller": controller,
        "flow_file": config["flowFile"],
        "simulator_seed": seed,
        "simulation_steps": steps,
        "action_interval_seconds": action_interval * world.interval,
        "simulation_time_end": float(world.eng.get_current_time()),
        "average_travel_time_completed_vehicles_seconds": float(world.get_average_travel_time()),
        "completed_vehicles": completed,
        "eligible_demand_vehicles": eligible,
        "completion_rate": rate,
        "active_or_waiting_vehicles_at_end": active,
        "mean_waiting_vehicles_per_decision": statistics.mean(queue_samples),
        "max_waiting_vehicles_at_decision": max(queue_samples),
        "mean_active_or_waiting_vehicles_per_decision": statistics.mean(active_samples),
        "replay": str(replay),
        "roadnet_log": str(roadnet_log),
        "runtime_config": str(runtime),
        "elapsed_seconds": time.perf_counter() - started,
        "interpretation": [
            "Average travel time is for completed vehicles reported by CityFlow.",
            "Completion rate uses demand scheduled by the terminal tick; active/waiting vehicles are reported separately.",
            "This is one seed on one seen training network; compare only runs with the same flow, seed, horizon, and action interval.",
        ],
    }
    if checkpoint is not None:
        result["student_checkpoint"] = str(Path(checkpoint).resolve())
        result["student_checkpoint_sha256"] = sha256(checkpoint)
    write_json(output / "metrics.json", result)
    if not replay.is_file() or replay.stat().st_size == 0 or not roadnet_log.is_file():
        raise RuntimeError("CityFlow did not produce both requested replay artifacts")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", help="required only for --controller student")
    parser.add_argument("--controller", choices=("student", "dqn", "fixedtime", "maxpressure"),
                        default="student")
    parser.add_argument("--manifest", default="traffic_distill/dqn_smoke_manifest.json")
    parser.add_argument("--network", default="hz4x4")
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=3600)
    parser.add_argument("--action-interval", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2)
    args = parser.parse_args(argv)
    checkpoint = None if args.checkpoint is None else Path(args.checkpoint).resolve()
    if args.controller == "student" and checkpoint is None:
        parser.error("--checkpoint is required for the student controller")
    if checkpoint is not None and not checkpoint.is_file():
        parser.error("checkpoint not found: " + str(checkpoint))
    if args.steps < 1 or args.action_interval < 1 or args.steps % args.action_interval:
        parser.error("steps/action-interval must be positive and steps divisible by action interval")
    output = Path(args.output).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("refusing to overwrite nonempty output: " + str(output))
    output.mkdir(parents=True, exist_ok=True)
    spec = _load_spec(Path(args.manifest).resolve(), args.network)
    result = run_evaluation(checkpoint, spec, output, controller=args.controller, steps=args.steps,
                            action_interval=args.action_interval, seed=args.seed)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return result


if __name__ == "__main__":
    main()
