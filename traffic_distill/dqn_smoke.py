"""Real frozen DQN -> CityFlow demonstrations -> ORIGINAL student smoke run.

Run from the LibSignal root in an environment with CityFlow and its existing
agent dependencies (e.g. the tsc container). No original simulator config,
teacher weights or running trainer is changed. All runtime configs and results
go under a NEW output directory. The original student/model/loss is unchanged.

This deliberately uses HARD greedy actions from one fixed teacher per network.
There is no cross-teacher quality ranking, arbitrary Q-scale calibration, or
claim of improved traffic performance. Separate episodes/time windows test
multi-network execution, not unseen-network generalization.
"""

import argparse
from collections import Counter
from copy import deepcopy
import gc
import hashlib
import json
from numbers import Integral
from pathlib import Path
import re
import time
from types import SimpleNamespace

import numpy as np
import torch

from .cityflow import CityFlowMovementAdapter
from .collector import AtomicJSONLWriter, DecisionCollector, query_q_teacher
from .data import validate_record
from .policy import StudentPolicy
from .train import main as train_student


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def runtime_config(spec, seed):
    """Copy settings in memory; never call the config-mutating Runner interface."""
    config = json.loads(Path(spec["sim_config"]).read_text(encoding="utf-8"))
    config = deepcopy(config)
    config["dir"] = str(Path(config["dir"]).resolve()) + "/"
    if "flow_file" in spec:
        config["flowFile"] = spec["flow_file"]
    config.update(seed=seed, saveReplay=False, rlTrafficLight=True)
    # CityFlow still expects log keys, but replay is disabled. Even if enabled
    # later, stale paths must not point to another experiment's output.
    config["roadnetLogFile"] = "unused_distillation_roadnet.json"
    config["replayLogFile"] = "unused_distillation_replay.txt"
    for key in ("roadnetFile", "flowFile"):
        if not (Path(config["dir"]) / config[key]).is_file():
            raise FileNotFoundError(Path(config["dir"]) / config[key])
    return config


def build_world(spec, output, tag, seed):
    from world.world_cityflow import World

    config = runtime_config(spec, seed)
    path = output / (spec["network_id"] + "_" + tag + ".cfg")
    config["roadnetLogFile"] = str(output / (spec["network_id"] + "_" + tag + "_unused_roadnet.json"))
    config["replayLogFile"] = str(output / (spec["network_id"] + "_" + tag + "_unused_replay.txt"))
    write_json(path, config)
    world = World(str(path), thread_num=1)
    if len(world.intersection_ids) != spec["expected_intersections"]:
        raise ValueError("controlled-node count changed for " + spec["network_id"])
    return world, config


def load_teachers(world, spec):
    """Load every local rank with native DQN lane/phase observation ordering."""
    from agent.dqn import DQNAgent
    from agent.dqn_lane_max_reward import DQNLaneMaxRewardAgent
    from common.registry import Registry
    from common.utils import load_config

    config, _, errors = load_config(spec["model_config"])
    model_name = config["model"]["name"]
    teacher_classes = {
        "dqn": DQNAgent,
        "dqn_lane_max_reward": DQNLaneMaxRewardAgent,
    }
    if errors or model_name not in teacher_classes:
        raise ValueError(
            "expected a supported DQN teacher configuration; got {!r}".format(model_name)
        )
    teacher_class = teacher_classes[model_name]
    # In-memory, current-process-only settings; no logger setup or file edits.
    Registry.mapping["trainer_mapping"]["setting"] = SimpleNamespace(param=config["trainer"])
    Registry.mapping["model_mapping"]["setting"] = SimpleNamespace(param=config["model"])
    agents, provenance = [], []
    for rank, iid in enumerate(world.intersection_ids):
        path = Path(spec["model_directory"]) / "{}_{}.pt".format(spec["checkpoint_episode"], rank)
        before = sha256(path)
        state = torch.load(path, map_location="cpu", weights_only=True)
        if any(not torch.isfinite(tensor).all() for tensor in state.values()):
            raise ValueError("nonfinite teacher weights: " + str(path))
        agent = teacher_class(world, rank)
        agent.model.load_state_dict(state, strict=True)
        agent.model.eval()
        agent.model.requires_grad_(False)
        agent.epsilon = 0.0
        if sha256(path) != before:
            raise RuntimeError("teacher checkpoint changed while loading: " + str(path))
        agents.append(agent)
        provenance.append({"rank": rank, "intersection_id": iid, "checkpoint": str(path),
                           "sha256": before, "observation_length": agent.ob_length,
                           "phase_ids": [int(x) for x in agent.inter.phases],
                           "input_lanes_in_order": [lane for road in agent.ob_generator.lanes for lane in road]})
    return agents, provenance


def greedy_actions(agents):
    result = {}
    for agent in agents:
        action = agent.get_action(agent.get_ob(), agent.get_phase(), test=True)
        if np.asarray(action).size != 1:
            raise ValueError("classic DQN must return one local action per agent")
        scalar = np.asarray(action).item()
        if isinstance(scalar, bool) or not isinstance(scalar, Integral):
            raise ValueError("DQN action must be an integer local phase index")
        value = int(scalar)
        if not 0 <= value < agent.action_space.n:
            raise ValueError("DQN returned an invalid phase index")
        result[agent.id] = value
    return result


def collect_episode(spec, output, split, *, seed, warmup, decisions, action_interval):
    started = time.perf_counter()
    world, config = build_world(spec, output, split, seed)
    agents, provenance = load_teachers(world, spec)
    world.reset()  # refresh info AFTER all observation generators subscribe
    adapter = CityFlowMovementAdapter(world, history_length=4,
                                     action_interval_seconds=action_interval * world.interval)
    flow_id = Path(config["flowFile"]).stem
    destination = output / (spec["network_id"] + "_" + split + ".jsonl")
    episode_id = "dqn_epoch{}_{}_simseed{}_warmup{}".format(spec["checkpoint_episode"], split, seed, warmup)
    by_id = {agent.id: agent for agent in agents}
    action_counts, nonempty_decisions = Counter(), 0
    with AtomicJSONLWriter(destination) as writer:
        collector = DecisionCollector(adapter, writer, network_id=spec["network_id"],
                                      flow_id=flow_id, episode_id=episode_id)
        for tick in range(warmup // action_interval + decisions):
            actions = greedy_actions(agents)
            if tick >= warmup // action_interval:
                def query(iid, observation):
                    return [query_q_teacher(
                        by_id[iid], "{}_dqn{}_rank{}".format(spec["network_id"], spec["checkpoint_episode"], by_id[iid].rank),
                        scale=1.0, quality=0.0, expected_phase_ids=observation["phase_ids"],
                        executed_action=actions[iid],
                        quality_source="not ranked: one fixed checkpoint; quality is an unused schema placeholder",
                    )]

                records = collector.capture(step=tick, teacher_query=query)
                for record in records:
                    validate_record(record)
                    action_counts[str(record["teachers"][0]["action"])] += 1
                nonempty_decisions += int(sum(world.eng.get_lane_vehicle_count().values()) > 0)
            for _ in range(action_interval):
                world.step([actions[iid] for iid in world.intersection_ids])
    result = {"network_id": spec["network_id"], "flow_id": flow_id, "split": split,
              "episode_id": episode_id, "simulator_seed": seed,
              "warmup_simulation_steps": warmup, "decision_snapshots": decisions,
              "intersections": len(agents), "records": decisions * len(agents),
              "nonempty_decisions": nonempty_decisions, "local_action_counts": dict(action_counts),
              "phase_count_range": [min(len(a.inter.phases) for a in agents), max(len(a.inter.phases) for a in agents)],
              "simulation_time_end": float(world.eng.get_current_time()),
              "movement_count_range": [min(len(x["movements"]) for x in adapter.layouts.values()),
                                       max(len(x["movements"]) for x in adapter.layouts.values())],
              "path": str(destination), "data_sha256": sha256(destination),
              "roadnet_sha256": sha256(Path(config["dir"]) / config["roadnetFile"]),
              "flow_sha256": sha256(Path(config["dir"]) / config["flowFile"]),
              "teachers": provenance, "elapsed_seconds": time.perf_counter() - started}
    write_json(output / (spec["network_id"] + "_" + split + "_summary.json"), result)
    print("collected network={} split={} junctions={} records={} nonempty={}/{} elapsed={:.2f}s".format(
        spec["network_id"], split, len(agents), result["records"], nonempty_decisions, decisions,
        result["elapsed_seconds"]), flush=True)
    return result


def combine_records(paths, destination, networks=None):
    count = 0
    with AtomicJSONLWriter(destination) as writer:
        for path in paths:
            with Path(path).open(encoding="utf-8") as source:
                for line in source:
                    record = json.loads(line)
                    if networks is None or record["network_id"] in networks:
                        writer.write(record)
                        count += 1
    if count == 0:
        raise ValueError("no records selected")
    return count


def deployment_smoke(spec, output, checkpoint, action_interval, decisions=3):
    world, _ = build_world(spec, output, "student_deployment", 2)
    world.reset()
    adapter = CityFlowMovementAdapter(world, history_length=4,
                                     action_interval_seconds=action_interval * world.interval)
    policy = StudentPolicy.from_checkpoint(checkpoint, adapter, device="cpu")
    policy.reset()
    for tick in range(decisions):
        actions = policy.act(world.intersection_ids, tick)
        for iid, action in actions.items():
            if not 0 <= action < len(world.id2intersection[iid].phases):
                raise RuntimeError("student produced an invalid phase")
        for _ in range(action_interval):
            world.step([actions[iid] for iid in world.intersection_ids])
    result = {"network_id": spec["network_id"], "intersections": len(world.intersection_ids),
              "decisions": decisions, "simulation_time_end": float(world.eng.get_current_time()),
              "legal_actions": True, "teacher_loaded": False,
              "interpretation": "execution smoke only; no traffic-performance comparison"}
    print("student deployment OK: " + json.dumps(result), flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="traffic_distill/dqn_smoke_manifest.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--train-decisions", type=int, default=24)
    parser.add_argument("--val-decisions", type=int, default=12)
    parser.add_argument("--train-warmup", type=int, default=120)
    parser.add_argument("--val-warmup", type=int, default=600)
    parser.add_argument("--action-interval", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    for name in ("epochs", "train_decisions", "val_decisions", "action_interval", "batch_size"):
        if getattr(args, name) < 1:
            parser.error(name + " must be positive")
    for name in ("train_warmup", "val_warmup"):
        if getattr(args, name) < 0 or getattr(args, name) % args.action_interval:
            parser.error(name + " must be nonnegative and divisible by action interval")
    if args.val_warmup < args.train_warmup + args.train_decisions * args.action_interval:
        parser.error("use a later, disjoint validation time window")
    specs = json.loads(Path(args.manifest).read_text(encoding="utf-8"))["networks"]
    names = [spec["network_id"] for spec in specs]
    if not names or len(names) != len(set(names)) or any(not re.fullmatch(r"[A-Za-z0-9_-]+", name) for name in names):
        parser.error("manifest needs distinct filesystem-safe network IDs")
    output = Path(args.output).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("refusing to overwrite nonempty output: " + str(output))
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    source_configs = {spec["sim_config"]: sha256(spec["sim_config"]) for spec in specs}
    write_json(output / "run_manifest.json", {"arguments": vars(args), "networks": specs,
               "source_config_sha256": source_configs, "torch_version": str(torch.__version__),
               "teacher_training_seed": "unknown in bare historical checkpoints",
               "checkpoint_provenance_limit": "rank/phase/lane order follows current matching roadnet; historical mapping hashes unavailable",
               "label_kind": "hard greedy DQN action; no calibrated Q distributions or teacher ranking"})
    started = time.perf_counter()
    collection = []
    for spec in specs:
        for split, seed, warmup, decisions in (("train", 0, args.train_warmup, args.train_decisions),
                                              ("val", 1, args.val_warmup, args.val_decisions)):
            collection.append(collect_episode(spec, output, split, seed=seed, warmup=warmup,
                                              decisions=decisions, action_interval=args.action_interval))
            gc.collect()
    for split in ("train", "val"):
        combine_records([row["path"] for row in collection if row["split"] == split], output / (split + ".jsonl"))
    metrics = train_student(["--train", str(output / "train.jsonl"), "--val", str(output / "val.jsonl"),
                             "--split-by", "episode", "--epochs", str(args.epochs), "--seed", str(args.seed),
                             "--batch-size", str(args.batch_size), "--threads", "1", "--device", "cpu",
                             "--output", str(output / "student")])
    deployment = []
    for spec in specs:
        deployment.append(deployment_smoke(spec, output, output / "student" / "best.pt", args.action_interval))
        gc.collect()
    unchanged = all(sha256(path) == checksum for path, checksum in source_configs.items())
    if not unchanged:
        raise RuntimeError("a source simulator config changed during the run; investigate external edits")
    report = {"complete": True, "student_variant": "original traffic_distill, unchanged architecture/loss",
              "synthetic": False, "label_kind": "action", "networks": names,
              "train_records": sum(row["records"] for row in collection if row["split"] == "train"),
              "val_records": sum(row["records"] for row in collection if row["split"] == "val"),
              "collection_summaries": [dict((key, value) for key, value in row.items() if key != "teachers") for row in collection],
              "training": metrics, "deployment": deployment,
              "source_simulator_configs_unchanged": unchanged, "elapsed_seconds": time.perf_counter() - started,
              "limitations": ["Short functional smoke, not converged or traffic-performance evaluation.",
                              "All networks occur in training: no claim of unseen-network generalization.",
                              "Different episodes/seeds and disjoint time windows; not independent traffic demands.",
                              "Single fixed epoch200 checkpoint, not validation-selected best teacher.",
                              "With hard targets, teacher KL is action negative log likelihood (cross entropy)."]}
    write_json(output / "summary.json", report)
    print("COMPLETE: " + str(output / "summary.json"), flush=True)
    return report


if __name__ == "__main__":
    main()
