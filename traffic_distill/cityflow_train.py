"""Collect frozen-DQN CityFlow demonstrations, then train the original student.

This is supervised policy distillation, not 300 new DQN episodes: CityFlow
collection precedes student epochs. It does not use the earlier tiny smoke
dataset. Source configurations/checkpoints are read-only; all results live in
one fresh run directory. Use the log plus status.json to inspect a detached run.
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

from .dqn_smoke import collect_episode, combine_records, deployment_smoke, sha256, write_json
from .train import main as train_student


def save_status(path, status):
    """Atomic progress metadata, so readers never see half a JSON object."""
    value = dict(status, updated_utc=datetime.now(timezone.utc).isoformat(),
                 process_id=os.getpid())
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


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="traffic_distill/dqn_smoke_manifest.json")
    parser.add_argument("--output", required=True, help="new or empty run directory")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--keep-every", type=int, default=100)
    parser.add_argument("--train-decisions", type=int, default=240)
    parser.add_argument("--val-decisions", type=int, default=84)
    parser.add_argument("--train-warmup", type=int, default=120)
    parser.add_argument("--val-warmup", type=int, default=2700)
    parser.add_argument("--action-interval", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=1, help="student CPU threads; CityFlow uses one")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    for name in ("epochs", "save_every", "keep_every", "train_decisions", "val_decisions",
                 "action_interval", "batch_size", "threads"):
        if getattr(args, name) < 1:
            parser.error(name + " must be positive")
    if args.keep_every % args.save_every:
        parser.error("keep-every must be a multiple of save-every")
    for name in ("train_warmup", "val_warmup"):
        if getattr(args, name) < 0 or getattr(args, name) % args.action_interval:
            parser.error(name + " must be nonnegative and divisible by action interval")
    if args.val_warmup < args.train_warmup + args.train_decisions * args.action_interval:
        parser.error("validation must use a later, disjoint simulation time window")
    manifest_path = Path(args.manifest).resolve()
    specs = json.loads(manifest_path.read_text(encoding="utf-8"))["networks"]
    names = [spec["network_id"] for spec in specs]
    if not names or len(names) != len(set(names)) or any(not re.fullmatch(r"[A-Za-z0-9_-]+", name) for name in names):
        parser.error("manifest needs distinct filesystem-safe network IDs")
    output = Path(args.output).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("refusing to overwrite nonempty output: " + str(output))
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    status = {"state": "starting", "target_epochs": args.epochs, "networks": names,
              "metrics_path": str(output / "student" / "metrics.json"),
              "checkpoint_directory": str(output / "student" / "checkpoints"),
              "save_every": args.save_every, "keep_every": args.keep_every}
    started = time.perf_counter()
    status_path = output / "status.json"
    save_status(status_path, status)
    try:
        source_hashes = {spec["sim_config"]: sha256(spec["sim_config"]) for spec in specs}
        code_files = [Path(__file__), Path(__file__).with_name("dqn_smoke.py"),
                      Path(__file__).with_name("train.py"), Path(__file__).with_name("model.py"),
                      Path(__file__).with_name("losses.py"), Path(__file__).with_name("checkpoints.py")]
        write_json(output / "run_manifest.json", {
            "arguments": vars(args), "networks": specs, "torch_version": str(torch.__version__),
            "manifest_sha256": sha256(manifest_path), "source_config_sha256": source_hashes,
            "source_code_sha256": {str(path): sha256(path) for path in code_files},
            "student_variant": "original traffic_distill; no communication or enhanced mechanisms",
            "label_kind": "hard greedy action from fixed epoch200 DQN teachers; no quality ranking",
            "checkpoint_policy": "save every {} epochs; at multiples of {} prune only this run's non-milestone periodic files; keep best.pt".format(args.save_every, args.keep_every),
            "data_split": "all three networks in both sets; different simulator seeds/episodes and disjoint time windows",
            "teacher_provenance": "historical bare target-network state_dict; original model seed/mapping hashes unavailable",
        })
        collection = []
        for spec in specs:
            for split, seed, warmup, decisions in (("train", 0, args.train_warmup, args.train_decisions),
                                                  ("val", 1, args.val_warmup, args.val_decisions)):
                status.update(state="collecting", current_network=spec["network_id"], current_split=split,
                              completed_collections=len(collection))
                save_status(status_path, status)
                print("COLLECT network={} split={} snapshots={} warmup={} (CPU, no replay)".format(
                    spec["network_id"], split, decisions, warmup), flush=True)
                collection.append(collect_episode(spec, output, split, seed=seed, warmup=warmup,
                                                  decisions=decisions, action_interval=args.action_interval))
                gc.collect()
        counts = {}
        for split in ("train", "val"):
            counts[split] = combine_records([row["path"] for row in collection if row["split"] == split],
                                             output / (split + ".jsonl"))
        write_json(output / "collection_summary.json", {
            "records": counts,
            "episodes": [{key: value for key, value in row.items() if key != "teachers"} for row in collection],
        })
        if any(sha256(path) != checksum for path, checksum in source_hashes.items()):
            raise RuntimeError("source simulator config changed during collection; check external edits")
        status.update(state="training", records=counts, completed_collections=len(collection))
        status.pop("current_network", None)
        status.pop("current_split", None)
        save_status(status_path, status)
        print("TRAIN original student: epochs={} train_records={} val_records={} save_every={} keep_every={}".format(
            args.epochs, counts["train"], counts["val"], args.save_every, args.keep_every), flush=True)
        metrics = train_student([
            "--train", str(output / "train.jsonl"), "--val", str(output / "val.jsonl"),
            "--split-by", "episode", "--epochs", str(args.epochs), "--seed", str(args.seed),
            "--batch-size", str(args.batch_size), "--threads", str(args.threads), "--device", "cpu",
            "--save-every", str(args.save_every), "--keep-every", str(args.keep_every),
            "--output", str(output / "student"),
        ])
        status.update(state="deployment_check", completed_epochs=args.epochs)
        save_status(status_path, status)
        deployment = []
        for spec in specs:
            deployment.append(deployment_smoke(spec, output, output / "student" / "best.pt", args.action_interval))
            gc.collect()
        report = {"complete": True, "epochs": args.epochs, "records": counts, "networks": names,
                  "best_epoch": metrics["best_epoch"], "best_macro_teacher_kl": metrics["best_macro_teacher_kl"],
                  "deployment": deployment, "elapsed_seconds": time.perf_counter() - started,
                  "limitations": ["Supervised imitation on seen networks, not unseen-network generalization.",
                                  "Travel time/throughput improvements have not been measured.",
                                  "One frozen checkpoint per network/junction, no teacher ranking or calibrated Q distillation."]}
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
