"""Collect the original frozen-DQN demonstrations as graph snapshots and train
the phase-communication student.

This parallels ``traffic_distill.cityflow_train`` exactly in teacher manifest,
seeds, warmups, decision counts, and train/validation time windows.  The old
local JSONL cannot be reused because a communication snapshot must contain all
junctions from one network at one simulator instant.
"""

import argparse
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import re
import tempfile
import time
import traceback

import numpy as np
import torch

from traffic_distill.dqn_smoke import build_world, greedy_actions, load_teachers, sha256, write_json

from .cityflow import CommunicationAdapter
from .collector import AtomicJSONLWriter, GraphDecisionCollector, query_q_teacher
from .policy import CommunicationPolicy
from .train import main as train_student


def save_status(path, status):
    value = dict(status, updated_utc=datetime.now(timezone.utc).isoformat(), process_id=os.getpid())
    fd, temporary = tempfile.mkstemp(prefix=".status-", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def collect_episode(spec, output, split, *, seed, warmup, decisions, action_interval):
    """Record complete synchronized graph snapshots while executing fixed DQN."""
    started = time.perf_counter()
    world, config = build_world(spec, output, split + "_graph", seed)
    agents, provenance = load_teachers(world, spec)
    world.reset()  # subscriptions from every local DQN must exist before reset
    adapter = CommunicationAdapter(world, history_length=4,
                                   action_interval_seconds=action_interval * world.interval)
    destination = output / (spec["network_id"] + "_" + split + "_graphs.jsonl")
    episode_id = "dqn_epoch{}_{}_simseed{}_warmup{}".format(
        spec["checkpoint_episode"], split, seed, warmup)
    by_id = {agent.id: agent for agent in agents}
    with AtomicJSONLWriter(destination) as writer:
        collector = GraphDecisionCollector(adapter, writer, network_id=spec["network_id"],
                                           flow_id=Path(config["flowFile"]).stem,
                                           episode_id=episode_id)
        for tick in range(warmup // action_interval + decisions):
            actions = greedy_actions(agents)
            if tick >= warmup // action_interval:
                def query(iid, observation):
                    agent = by_id[iid]
                    return [query_q_teacher(
                        agent, "{}_dqn{}_rank{}".format(spec["network_id"], spec["checkpoint_episode"], agent.rank),
                        scale=1.0, quality=0.0, expected_phase_ids=observation["phase_ids"],
                        executed_action=actions[iid],
                        quality_source="not ranked: one fixed checkpoint; quality is an unused schema placeholder",
                    )]
                collector.capture(step=tick, teacher_query=query)
            for _ in range(action_interval):
                world.step([actions[iid] for iid in world.intersection_ids])
    return {
        "network_id": spec["network_id"], "flow_id": Path(config["flowFile"]).stem,
        "split": split, "episode_id": episode_id, "simulator_seed": seed,
        "warmup_simulation_steps": warmup, "graph_snapshots": decisions,
        "junction_decisions": decisions * len(world.intersection_ids), "path": str(destination),
        "data_sha256": sha256(destination), "teachers": provenance,
        "elapsed_seconds": time.perf_counter() - started,
    }


def combine_graphs(paths, destination):
    count = 0
    with AtomicJSONLWriter(destination) as writer:
        for path in paths:
            with Path(path).open(encoding="utf-8") as source:
                for line in source:
                    writer.write(json.loads(line))
                    count += 1
    if not count:
        raise ValueError("no graph snapshots collected")
    return count


def deployment_smoke(spec, output, checkpoint, action_interval):
    world, _ = build_world(spec, output, "comm_deployment", 2)
    world.reset()
    adapter = CommunicationAdapter(world, history_length=4,
                                   action_interval_seconds=action_interval * world.interval)
    policy = CommunicationPolicy.from_checkpoint(checkpoint, adapter, device="cpu")
    policy.reset()
    for decision in range(3):
        result = policy.act(decision)
        actions = result["actions"] if isinstance(result, dict) and "actions" in result else result
        if set(actions) != set(world.intersection_ids):
            raise RuntimeError("communication policy omitted a controlled intersection")
        for iid, action in actions.items():
            if not 0 <= action < len(world.id2intersection[iid].phases):
                raise RuntimeError("communication policy produced an invalid phase")
        for _ in range(action_interval):
            world.step([actions[iid] for iid in world.intersection_ids])
    return {"network_id": spec["network_id"], "intersections": len(world.intersection_ids),
            "decisions": 3, "simulation_time_end": float(world.eng.get_current_time()),
            "legal_actions": True, "teacher_loaded": False,
            "interpretation": "execution smoke only; no traffic-performance comparison"}


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="traffic_distill/dqn_smoke_manifest.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--train-decisions", type=int, default=240)
    parser.add_argument("--val-decisions", type=int, default=84)
    parser.add_argument("--train-warmup", type=int, default=120)
    parser.add_argument("--val-warmup", type=int, default=2700)
    parser.add_argument("--action-interval", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4, help="whole graph snapshots")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=1)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    for name in ("epochs", "train_decisions", "val_decisions", "action_interval", "batch_size", "threads"):
        if getattr(args, name) < 1:
            raise ValueError(name + " must be positive")
    for name in ("train_warmup", "val_warmup"):
        if getattr(args, name) < 0 or getattr(args, name) % args.action_interval:
            raise ValueError(name + " must be nonnegative and divisible by action interval")
    if args.val_warmup < args.train_warmup + args.train_decisions * args.action_interval:
        raise ValueError("validation must use a later, disjoint simulation time window")
    output = Path(args.output).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("refusing to overwrite nonempty output: " + str(output))
    output.mkdir(parents=True, exist_ok=True)
    manifest = Path(args.manifest).resolve()
    specs = json.loads(manifest.read_text(encoding="utf-8"))["networks"]
    names = [spec["network_id"] for spec in specs]
    if not names or len(names) != len(set(names)) or any(not re.fullmatch(r"[A-Za-z0-9_-]+", name) for name in names):
        raise ValueError("manifest needs distinct filesystem-safe network IDs")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    status_path = output / "status.json"
    status = {"state": "starting", "target_epochs": args.epochs, "networks": names,
              "metrics_path": str(output / "student" / "metrics.json")}
    save_status(status_path, status)
    started = time.perf_counter()
    try:
        source_hashes = {spec["sim_config"]: sha256(spec["sim_config"]) for spec in specs}
        write_json(output / "run_manifest.json", {
            "arguments": vars(args), "networks": specs, "manifest_sha256": sha256(manifest),
            "source_config_sha256": source_hashes,
            "student_variant": "traffic_distill_comm: synchronized phase-pair graph communication",
            "label_kind": "hard greedy action from fixed epoch200 DQN teachers; no quality ranking",
            "data_split": "same seeds and disjoint time windows as original local student; graph snapshots are re-collected",
        })
        collection = []
        for spec in specs:
            for split, seed, warmup, decisions in (("train", 0, args.train_warmup, args.train_decisions),
                                                   ("val", 1, args.val_warmup, args.val_decisions)):
                status.update(state="collecting", current_network=spec["network_id"], current_split=split,
                              completed_collections=len(collection))
                save_status(status_path, status)
                print("COLLECT graph network={} split={} snapshots={} warmup={}".format(
                    spec["network_id"], split, decisions, warmup), flush=True)
                collection.append(collect_episode(spec, output, split, seed=seed, warmup=warmup,
                                                  decisions=decisions, action_interval=args.action_interval))
                gc.collect()
        counts = {split: combine_graphs([row["path"] for row in collection if row["split"] == split],
                                        output / (split + ".jsonl")) for split in ("train", "val")}
        write_json(output / "collection_summary.json", {"graph_snapshots": counts, "episodes": collection})
        if any(sha256(path) != checksum for path, checksum in source_hashes.items()):
            raise RuntimeError("source simulator config changed during collection")
        status.update(state="training", graph_snapshots=counts, completed_collections=len(collection))
        status.pop("current_network", None)
        status.pop("current_split", None)
        save_status(status_path, status)
        metrics = train_student([
            "--train", str(output / "train.jsonl"), "--val", str(output / "val.jsonl"),
            "--split-by", "episode", "--epochs", str(args.epochs), "--seed", str(args.seed),
            "--batch-size", str(args.batch_size), "--threads", str(args.threads), "--device", "cpu",
            "--output", str(output / "student"),
        ])
        status.update(state="deployment_check", completed_epochs=args.epochs)
        save_status(status_path, status)
        deployment = [deployment_smoke(spec, output, output / "student" / "best.pt", args.action_interval)
                      for spec in specs]
        report = {"complete": True, "epochs": args.epochs, "graph_snapshots": counts, "networks": names,
                  "best_epoch": metrics["best_epoch"], "best_macro_teacher_kl": metrics["best_macro_teacher_kl"],
                  "deployment": deployment, "elapsed_seconds": time.perf_counter() - started,
                  "limitations": ["Supervised imitation on seen networks, not unseen-network generalization.",
                                  "Graph snapshots were re-collected from the same teacher/time-window protocol; they are not the old local JSONL.",
                                  "Traffic performance has not yet been measured."]}
        write_json(output / "summary.json", report)
        status.update(state="complete", best_epoch=metrics["best_epoch"], elapsed_seconds=report["elapsed_seconds"])
        save_status(status_path, status)
        print("COMPLETE: " + str(output / "summary.json"), flush=True)
        return report
    except BaseException as error:
        status.update(state="failed", error=repr(error), traceback=traceback.format_exc(),
                      elapsed_seconds=time.perf_counter() - started)
        save_status(status_path, status)
        raise


if __name__ == "__main__":
    main()
