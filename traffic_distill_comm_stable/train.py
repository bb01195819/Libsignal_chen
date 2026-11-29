"""Train the stable V2 phase-communication student.

The neural architecture and graph schema are unchanged from
``traffic_distill_comm``.  This trainer addresses the observed late-epoch
overfitting with no-replacement scenario interleaving, hard-action label
smoothing, EMA validation/deployment weights, adaptive learning rate, robust
multi-scenario selection, early stopping, and auditable deployment checkpoints.

Example plumbing check::

    python -m traffic_distill_comm_stable.train --demo --output /tmp/comm-stable-demo
"""

import argparse
from collections import Counter
from dataclasses import asdict
from functools import partial
import hashlib
import math
import os
from pathlib import Path
import random
import tempfile
import time
from typing import Any, Dict, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

import traffic_distill_comm

from traffic_distill_comm.train import (
    _scenario,
    _synthetic_records,
    _to_device,
    _write_json,
    _write_jsonl,
    check_split,
    evaluate,
    graph_distillation_loss,
)

from . import FEATURE_SCHEMA, MODEL_VARIANT
from .data import FEATURE_LAYOUT, GraphJSONLDataset, collate_graphs
from .model import CommunicationConfig, CommunicationStudent
from .training_utils import (
    EarlyStopper,
    ExponentialMovingAverage,
    ScenarioRoundRobinSampler,
    add_robust_validation_metrics,
    optimizer_parameter_groups,
    scenario_loss_baselines,
    smooth_action_targets,
)


def _atomic_torch_save(value: Any, destination: Path) -> None:
    """Write a checkpoint beside its target, then atomically publish it."""

    descriptor, temporary = tempfile.mkstemp(prefix="." + destination.name + "-", dir=str(destination.parent))
    os.close(descriptor)
    try:
        torch.save(value, temporary)
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _python_source_hashes(directory: Path) -> Dict[str, str]:
    """Record exact implementation sources when V4 deliberately reuses V2."""

    hashes = {}
    for path in sorted(directory.glob("*.py")):
        if path.name.startswith("test_"):
            continue
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def _checkpoint(
    model: CommunicationStudent,
    ema: ExponentialMovingAverage,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    model_config: CommunicationConfig,
    loss_config: Dict[str, Any],
    run_config: Dict[str, Any],
    epoch: int,
    global_step: int,
    validation: Dict[str, Any],
    raw_validation: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        # Policy loaders consume EMA weights without requiring special logic.
        "model_state_dict": ema.model_state_dict(),
        # Raw weights and full EMA state retain audit/research flexibility.
        "raw_model_state_dict": {name: value.detach().clone() for name, value in model.state_dict().items()},
        "ema_state_dict": ema.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "model_config": asdict(model_config),
        "loss_config": loss_config,
        "feature_schema": FEATURE_SCHEMA,
        "run_config": run_config,
        "model_variant": MODEL_VARIANT,
        "deployment_weights": "exponential_moving_average",
        "epoch": epoch,
        "global_step": global_step,
        "validation": validation,
        "raw_validation": raw_validation,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", help="V2-compatible training graph JSONL")
    parser.add_argument("--val", help="V2-compatible held-out validation graph JSONL")
    parser.add_argument("--output", required=True, help="new or empty output directory")
    parser.add_argument("--demo", action="store_true", help="synthetic pipeline check; not traffic evidence")
    parser.add_argument("--split-by", choices=("network", "flow", "episode"), default="network")
    parser.add_argument("--epochs", type=int, default=None, help="maximum epochs; default 3 demo, 100 real")
    parser.add_argument("--batch-size", type=int, default=4, help="whole graph snapshots per batch")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--minimum-learning-rate", type=float, default=1e-5)
    parser.add_argument("--scheduler-factor", type=float, default=0.5)
    parser.add_argument("--scheduler-patience", type=int, default=3)
    parser.add_argument("--no-plateau-scheduler", action="store_true")
    parser.add_argument("--early-stopping-patience", type=int, default=12,
                        help="zero disables early stopping")
    parser.add_argument("--minimum-epochs", type=int, default=15)
    parser.add_argument("--early-stopping-relative-delta", type=float, default=0.002)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--action-label-smoothing", type=float, default=0.05,
                        help="uniform smoothing applied to hard-action labels during training only")
    parser.add_argument("--worst-scenario-weight", type=float, default=0.25,
                        help="weight on worst scenario's initial-loss-normalized ratio")
    parser.add_argument("--top-k", type=int, default=3, help="retain this many offline checkpoint candidates")
    parser.add_argument("--legacy-replacement-sampler", action="store_true",
                        help="ablation: restore V2 inverse-count sampling with replacement")
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--teacher-mode", choices=("best", "mixture"), default="best")
    parser.add_argument("--quality-temperature", type=float, default=1.0)
    parser.add_argument("--hard-margin", type=float, default=0.05)
    parser.add_argument("--ce-weight", type=float, default=0.2)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--spatial-layers", type=int, default=2)
    parser.add_argument("--temporal-layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--phase-layers", type=int, default=1)
    parser.add_argument("--communication-rounds", type=int, default=1)
    parser.add_argument("--no-communication", action="store_true", help="matched local-backbone ablation")
    return parser


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.demo and (args.train or args.val):
        parser.error("--demo generates its own data; omit --train and --val")
    if not args.demo and (not args.train or not args.val):
        parser.error("provide both --train and --val, or use --demo")
    args.epochs = args.epochs if args.epochs is not None else (3 if args.demo else 100)
    positive_ints = ("epochs", "batch_size", "threads", "minimum_epochs", "top_k", "d_model", "nhead",
                     "spatial_layers", "temporal_layers", "phase_layers", "communication_rounds")
    for key in positive_ints:
        if isinstance(getattr(args, key), bool) or getattr(args, key) < 1:
            parser.error("--{} must be positive".format(key.replace("_", "-")))
    for key in ("scheduler_patience", "early_stopping_patience"):
        if isinstance(getattr(args, key), bool) or getattr(args, key) < 0:
            parser.error("--{} must be nonnegative".format(key.replace("_", "-")))
    for key in ("temperature", "quality_temperature", "learning_rate", "minimum_learning_rate"):
        value = getattr(args, key)
        if not math.isfinite(value) or value <= 0:
            parser.error("--{} must be positive and finite".format(key.replace("_", "-")))
    for key in ("weight_decay", "ce_weight", "worst_scenario_weight"):
        value = getattr(args, key)
        if not math.isfinite(value) or value < 0:
            parser.error("--{} must be nonnegative and finite".format(key.replace("_", "-")))
    if not 0 <= args.hard_margin <= 1 or not 0 <= args.dropout < 1:
        parser.error("hard margin must be in [0,1], and dropout in [0,1)")
    if not 0 <= args.action_label_smoothing < 1:
        parser.error("--action-label-smoothing must be in [0,1)")
    if not 0 <= args.ema_decay < 1:
        parser.error("--ema-decay must be in [0,1)")
    if not 0 <= args.early_stopping_relative_delta < 1:
        parser.error("--early-stopping-relative-delta must be in [0,1)")
    if not 0 < args.scheduler_factor < 1:
        parser.error("--scheduler-factor must be in (0,1)")
    if args.minimum_learning_rate > args.learning_rate:
        parser.error("--minimum-learning-rate cannot exceed --learning-rate")
    if args.d_model % args.nhead:
        parser.error("--d-model must be divisible by --nhead")


def main(argv: Sequence[str] = None) -> Dict[str, Any]:
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_args(parser, args)
    output = Path(args.output).expanduser().resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("refusing to overwrite nonempty output path: {}".format(output))
    output.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable; use --device cpu")

    if args.demo:
        args.train = str(output / "synthetic_train.jsonl")
        args.val = str(output / "synthetic_val.jsonl")
        _write_jsonl(Path(args.train), _synthetic_records(args.seed, ["synthetic_A", "synthetic_B", "synthetic_C"]))
        _write_jsonl(Path(args.val), _synthetic_records(args.seed + 1, ["synthetic_heldout_D"]))
        print("SYNTHETIC DEMO: rule labels only; no CityFlow performance claim.", flush=True)

    train_data = GraphJSONLDataset(args.train)
    val_data = GraphJSONLDataset(args.val)
    split_summary = check_split(train_data.records, val_data.records, args.split_by)
    collate = partial(collate_graphs, temperature=args.temperature, teacher_mode=args.teacher_mode,
                      quality_temperature=args.quality_temperature, hard_margin=args.hard_margin)
    round_robin = None
    if args.legacy_replacement_sampler:
        scenario_sizes = Counter(_scenario(record) for record in train_data.records)
        weights = torch.tensor([1.0 / scenario_sizes[_scenario(record)] for record in train_data.records],
                               dtype=torch.double)
        generator = torch.Generator().manual_seed(args.seed)
        sampler = WeightedRandomSampler(weights, num_samples=len(train_data), replacement=True, generator=generator)
        sampling_description = "V2 inverse scenario-count sampling with replacement (ablation)"
    else:
        round_robin = ScenarioRoundRobinSampler(train_data.records, seed=args.seed)
        sampler = round_robin
        sampling_description = "scenario round-robin; within-scenario shuffle; every snapshot once without replacement"
    train_loader = DataLoader(train_data, batch_size=args.batch_size, sampler=sampler,
                              collate_fn=collate, num_workers=0)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False,
                            collate_fn=collate, num_workers=0)

    model_config = CommunicationConfig(
        d_model=args.d_model, nhead=args.nhead, spatial_layers=args.spatial_layers,
        temporal_layers=args.temporal_layers, phase_layers=args.phase_layers,
        dropout=args.dropout, communication_rounds=args.communication_rounds,
        communication_enabled=not args.no_communication,
    )
    model = CommunicationStudent(model_config).to(device)
    optimizer = torch.optim.AdamW(
        optimizer_parameter_groups(model, args.weight_decay), lr=args.learning_rate
    )
    scheduler = None if args.no_plateau_scheduler else torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=args.scheduler_factor, patience=args.scheduler_patience,
        min_lr=args.minimum_learning_rate,
    )
    ema = ExponentialMovingAverage(model, decay=args.ema_decay)
    stopper = EarlyStopper(args.early_stopping_patience, args.minimum_epochs,
                           args.early_stopping_relative_delta)

    loss_config = {
        "temperature": args.temperature,
        "ce_weight": args.ce_weight,
        "teacher_mode": args.teacher_mode,
        "quality_temperature": args.quality_temperature,
        "hard_margin": args.hard_margin,
        "action_label_smoothing": args.action_label_smoothing,
        "action_label_smoothing_scope": "training action-only rows; validation remains original",
    }
    run_config = dict(vars(args))
    run_config.update({
        "torch_version": str(torch.__version__),
        "numpy_version": str(np.__version__),
        "split": split_summary,
        "feature_schema": FEATURE_SCHEMA,
        "feature_layout": FEATURE_LAYOUT,
        "data_files": {
            "train": {"path": str(train_data.path), "sha256": train_data.sha256,
                      "bytes": train_data.size_bytes, "graph_snapshots": len(train_data)},
            "validation": {"path": str(val_data.path), "sha256": val_data.sha256,
                           "bytes": val_data.size_bytes, "graph_snapshots": len(val_data)},
        },
        "model_config": asdict(model_config),
        "loss_config": loss_config,
        "model_variant": MODEL_VARIANT,
        "derived_from": "traffic_distill_comm (V2); neural architecture and graph schema unchanged",
        "implementation_source_sha256": {
            "traffic_distill_comm": _python_source_hashes(Path(traffic_distill_comm.__file__).resolve().parent),
            "traffic_distill_comm_stable": _python_source_hashes(Path(__file__).resolve().parent),
        },
        "dataset_loading": "validated byte-offset index; graph JSON parsed lazily per requested snapshot",
        "sampling": sampling_description,
        "loss_reduction": "junction mean within graph, then graph mean",
        "optimizer": "AdamW; no decay on bias and one-dimensional normalization/scale parameters",
        "deployment_weights": "EMA",
        "selection_metric": "EMA mean initial-scenario-loss ratio + weight * worst initial-scenario-loss ratio",
        "selection_is_traffic_metric": False,
    })
    initial_evaluation = evaluate(model, val_loader, device, args.temperature)
    validation_baselines = scenario_loss_baselines(initial_evaluation)
    run_config["selection_baselines"] = [
        {"network_id": network, "flow_id": flow, "initial_teacher_kl": value}
        for (network, flow), value in sorted(validation_baselines.items())
    ]
    _write_json(output / "config.json", run_config)
    initial_raw = add_robust_validation_metrics(
        initial_evaluation, args.worst_scenario_weight, validation_baselines
    )
    history = []
    top_candidates = []
    best_score = float("inf")
    best_kl = float("inf")
    best_epoch = None
    global_step = 0
    stopped_early = False
    training_started = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        epoch_started = time.perf_counter()
        if round_robin is not None:
            round_robin.set_epoch(epoch - 1)
        model.train()
        loss_sum = 0.0
        samples = 0
        for cpu_batch in train_loader:
            batch = _to_device(cpu_batch, device)
            training_target = smooth_action_targets(
                batch["teacher_target"], batch["phase_mask"], batch["action_only"],
                args.action_label_smoothing,
            )
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch)["logits"]
            losses = graph_distillation_loss(
                logits, training_target, batch["phase_mask"], batch["graph_index"],
                hard_target=batch["hard_target"], temperature=args.temperature,
                ce_weight=args.ce_weight, action_only=batch["action_only"],
            )
            if not torch.isfinite(losses["loss"]):
                raise RuntimeError("nonfinite loss at epoch {}".format(epoch))
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()
            ema.update(model)
            global_step += 1
            count = len(batch["graph_metadata"])
            loss_sum += float(losses["loss"].item()) * count
            samples += count

        raw_validation = add_robust_validation_metrics(
            evaluate(model, val_loader, device, args.temperature), args.worst_scenario_weight,
            validation_baselines,
        )
        with ema.average_parameters(model):
            validation = add_robust_validation_metrics(
                evaluate(model, val_loader, device, args.temperature), args.worst_scenario_weight,
                validation_baselines,
            )
        score = float(validation["robust_selection_score"])
        if not math.isfinite(score):
            raise RuntimeError("nonfinite validation selection score at epoch {}".format(epoch))
        if scheduler is not None:
            scheduler.step(score)
        learning_rate = min(group["lr"] for group in optimizer.param_groups)
        row = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": loss_sum / samples,
            "validation": validation,
            "raw_validation": raw_validation,
            "learning_rate": learning_rate,
            "epoch_seconds": time.perf_counter() - epoch_started,
            "elapsed_seconds": time.perf_counter() - training_started,
        }
        history.append(row)
        payload = _checkpoint(model, ema, optimizer, scheduler, model_config, loss_config,
                              run_config, epoch, global_step, validation, raw_validation)
        _atomic_torch_save(payload, output / "last.pt")

        if score < best_score:
            best_score = score
            best_kl = float(validation["macro_teacher_kl"])
            best_epoch = epoch
            _atomic_torch_save(payload, output / "best.pt")

        qualifies = len(top_candidates) < args.top_k or score < max(item["score"] for item in top_candidates)
        if qualifies:
            candidate_path = output / "candidate_epoch_{:04d}.pt".format(epoch)
            _atomic_torch_save(payload, candidate_path)
            top_candidates.append({
                "epoch": epoch,
                "score": score,
                "macro_teacher_kl": float(validation["macro_teacher_kl"]),
                "path": candidate_path.name,
            })
            top_candidates.sort(key=lambda item: (item["score"], item["epoch"]))
            while len(top_candidates) > args.top_k:
                removed = top_candidates.pop()
                obsolete = output / removed["path"]
                if obsolete.exists():
                    obsolete.unlink()

        stopped_early = stopper.update(score, epoch)
        stop_reason = (
            "early_stopping_after_{}_epochs_without_relative_improvement".format(stopper.bad_epochs)
            if stopped_early else "maximum_epochs_not_yet_reached"
        )
        summary = {
            "synthetic": args.demo,
            "model_variant": MODEL_VARIANT,
            "initial_validation": initial_raw,
            "best_epoch": best_epoch,
            "best_macro_teacher_kl": best_kl,
            "best_robust_selection_score": best_score,
            "completed_epochs": epoch,
            "target_maximum_epochs": args.epochs,
            "stopped_early": stopped_early,
            "stop_reason": stop_reason,
            "top_candidates": top_candidates,
            "history": history,
            "global_step": global_step,
            "elapsed_seconds": time.perf_counter() - training_started,
            "interpretation": (
                "Offline teacher-imitation metrics only. Select among top candidates with a disjoint "
                "closed-loop CityFlow validation set before reporting final traffic performance."
            ),
        }
        _write_json(output / "metrics.json", summary)
        agreement = validation["macro_teacher_agreement"]
        agreement_text = "n/a" if agreement is None else "{:.3f}".format(agreement)
        print(
            "epoch={} train_loss={:.6f} ema_macro_kl={:.6f} ema_worst_kl={:.6f} "
            "robust_score={:.6f} raw_macro_kl={:.6f} agreement={} lr={:.7f} bad_epochs={}".format(
                epoch, loss_sum / samples, validation["macro_teacher_kl"],
                validation["worst_scenario_teacher_kl"], score,
                raw_validation["macro_teacher_kl"], agreement_text, learning_rate,
                stopper.bad_epochs,
            ),
            flush=True,
        )
        if stopped_early:
            break

    if not stopped_early:
        summary["stop_reason"] = "maximum_epochs_reached"
        _write_json(output / "metrics.json", summary)
    print(
        "Saved EMA deployment checkpoint {} and latest checkpoint {}; completed {} epochs.".format(
            output / "best.pt", output / "last.pt", summary["completed_epochs"]
        ),
        flush=True,
    )
    return summary


if __name__ == "__main__":
    main()
