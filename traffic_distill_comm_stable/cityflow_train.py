"""Collect V2-compatible CityFlow graphs and train the stable student."""

import argparse
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import re
import time
import traceback

import numpy as np
import torch

from traffic_distill.dqn_smoke import sha256, write_json
from traffic_distill_comm.cityflow_train import (
    collect_episode,
    combine_graphs,
    deployment_smoke as v2_deployment_smoke,
    save_status,
)

from . import MODEL_VARIANT
from .train import main as train_student


def deployment_smoke(spec, output, checkpoint, action_interval):
    """Validate stable/EMA provenance, then reuse the V2-compatible smoke."""

    metadata = torch.load(checkpoint, map_location="cpu")
    if metadata.get("model_variant") != MODEL_VARIANT:
        raise ValueError("expected a {} checkpoint".format(MODEL_VARIANT))
    if metadata.get("deployment_weights") != "exponential_moving_average":
        raise ValueError("stable deployment smoke requires EMA weights")
    return v2_deployment_smoke(spec, output, checkpoint, action_interval)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="traffic_distill/dqn_smoke_manifest.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=100, help="maximum stable-training epochs")
    parser.add_argument("--train-decisions", type=int, default=240)
    parser.add_argument("--val-decisions", type=int, default=84)
    parser.add_argument("--train-warmup", type=int, default=120)
    parser.add_argument("--val-warmup", type=int, default=2700)
    parser.add_argument("--action-interval", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4, help="whole graph snapshots")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--early-stopping-patience", type=int, default=12)
    parser.add_argument("--minimum-epochs", type=int, default=15)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--action-label-smoothing", type=float, default=0.05)
    parser.add_argument("--worst-scenario-weight", type=float, default=0.25)
    parser.add_argument("--top-k", type=int, default=3)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    for name in ("epochs", "train_decisions", "val_decisions", "action_interval", "batch_size",
                 "threads", "minimum_epochs", "top_k"):
        if getattr(args, name) < 1:
            raise ValueError(name + " must be positive")
    if args.early_stopping_patience < 0:
        raise ValueError("early_stopping_patience must be nonnegative")
    if not math.isfinite(args.ema_decay) or not 0 <= args.ema_decay < 1:
        raise ValueError("ema_decay must be finite and in [0, 1)")
    if (not math.isfinite(args.action_label_smoothing)
            or not 0 <= args.action_label_smoothing < 1):
        raise ValueError("action_label_smoothing must be finite and in [0, 1)")
    if not math.isfinite(args.worst_scenario_weight) or args.worst_scenario_weight < 0:
        raise ValueError("worst_scenario_weight must be finite and nonnegative")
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
    if not names or len(names) != len(set(names)) or any(
            not re.fullmatch(r"[A-Za-z0-9_-]+", name) for name in names):
        raise ValueError("manifest needs distinct filesystem-safe network IDs")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    status_path = output / "status.json"
    status = {
        "state": "starting",
        "target_maximum_epochs": args.epochs,
        "networks": names,
        "metrics_path": str(output / "student" / "metrics.json"),
        "model_variant": MODEL_VARIANT,
    }
    save_status(status_path, status)
    started = time.perf_counter()
    try:
        source_hashes = {spec["sim_config"]: sha256(spec["sim_config"]) for spec in specs}
        write_json(output / "run_manifest.json", {
            "arguments": vars(args),
            "networks": specs,
            "manifest_sha256": sha256(manifest),
            "source_config_sha256": source_hashes,
            "student_variant": MODEL_VARIANT,
            "derived_from": "traffic_distill_comm (V2)",
            "label_kind": "hard greedy action from each fixed DQN; train-only label smoothing is applied",
            "data_split": "V2 synchronized graphs with disjoint train/validation time windows",
        })
        collection = []
        for spec in specs:
            for split, seed, warmup, decisions in (
                ("train", 0, args.train_warmup, args.train_decisions),
                ("val", 1, args.val_warmup, args.val_decisions),
            ):
                status.update(state="collecting", current_network=spec["network_id"], current_split=split,
                              completed_collections=len(collection))
                save_status(status_path, status)
                print("COLLECT graph network={} split={} snapshots={} warmup={}".format(
                    spec["network_id"], split, decisions, warmup), flush=True)
                collection.append(collect_episode(
                    spec, output, split, seed=seed, warmup=warmup, decisions=decisions,
                    action_interval=args.action_interval,
                ))
                gc.collect()
        counts = {
            split: combine_graphs(
                [row["path"] for row in collection if row["split"] == split],
                output / (split + ".jsonl"),
            )
            for split in ("train", "val")
        }
        write_json(output / "collection_summary.json", {"graph_snapshots": counts, "episodes": collection})
        if any(sha256(path) != checksum for path, checksum in source_hashes.items()):
            raise RuntimeError("source simulator config changed during collection")
        status.update(state="training", graph_snapshots=counts, completed_collections=len(collection))
        status.pop("current_network", None)
        status.pop("current_split", None)
        save_status(status_path, status)
        metrics = train_student([
            "--train", str(output / "train.jsonl"),
            "--val", str(output / "val.jsonl"),
            "--split-by", "episode",
            "--epochs", str(args.epochs),
            "--seed", str(args.seed),
            "--batch-size", str(args.batch_size),
            "--threads", str(args.threads),
            "--device", "cpu",
            "--early-stopping-patience", str(args.early_stopping_patience),
            "--minimum-epochs", str(args.minimum_epochs),
            "--ema-decay", str(args.ema_decay),
            "--action-label-smoothing", str(args.action_label_smoothing),
            "--worst-scenario-weight", str(args.worst_scenario_weight),
            "--top-k", str(args.top_k),
            "--output", str(output / "student"),
        ])
        status.update(state="deployment_check", completed_epochs=metrics["completed_epochs"])
        save_status(status_path, status)
        deployment = [
            deployment_smoke(spec, output, output / "student" / "best.pt", args.action_interval)
            for spec in specs
        ]
        report = {
            "complete": True,
            "target_maximum_epochs": args.epochs,
            "completed_epochs": metrics["completed_epochs"],
            "stopped_early": metrics["stopped_early"],
            "graph_snapshots": counts,
            "networks": names,
            "best_epoch": metrics["best_epoch"],
            "best_macro_teacher_kl": metrics["best_macro_teacher_kl"],
            "best_robust_selection_score": metrics["best_robust_selection_score"],
            "deployment": deployment,
            "elapsed_seconds": time.perf_counter() - started,
            "limitations": [
                "Offline checkpoint selection is teacher imitation, not traffic performance.",
                "Collection is teacher-controlled and does not yet implement DAgger.",
                "Final traffic claims require disjoint closed-loop validation and test seeds.",
            ],
        }
        write_json(output / "summary.json", report)
        status.update(state="complete", best_epoch=metrics["best_epoch"],
                      completed_epochs=metrics["completed_epochs"], elapsed_seconds=report["elapsed_seconds"])
        save_status(status_path, status)
        print("COMPLETE: " + str(output / "summary.json"), flush=True)
        return report
    except BaseException as error:
        status.update(state="failed", error=repr(error), traceback=traceback.format_exc(),
                      elapsed_seconds=time.perf_counter() - started,
                      failed_utc=datetime.now(timezone.utc).isoformat())
        save_status(status_path, status)
        raise


if __name__ == "__main__":
    main()
