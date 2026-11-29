"""Train a shared supervised student; no traffic simulator is launched.

Example (synthetic labels, solely a plumbing check)::

    python -m traffic_distill.train --demo --output /tmp/distill-demo

Real JSONL records must use a common validation-quality metric and matched
candidate phase IDs.  The held-out network/flow must never determine teacher
selection or calibration.  Episode IDs identify complete simulator runs: keep
all decisions from a run under the same ID to enable leakage checks.
"""

import argparse
from collections import Counter, defaultdict
from functools import partial
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from . import FEATURE_SCHEMA
from .checkpoints import PeriodicCheckpoints, atomic_torch_save, validate_schedule
from .data import FEATURE_LAYOUT, IndexedJSONLRecordDataset, JSONLRecordDataset, collate_records
from .losses import distillation_loss
from .model import ModelConfig, UniversalSignalStudent


def _scenario(record: Mapping[str, Any]) -> Tuple[str, str]:
    return record["network_id"], record["flow_id"]


def _group(record: Mapping[str, Any], split_by: str) -> Tuple[str, ...]:
    if split_by == "network":
        return (record["network_id"],)
    if split_by == "flow":
        return record["network_id"], record["flow_id"]
    return record["network_id"], record["flow_id"], record["episode_id"]


def check_split(
    train_records: Sequence[Mapping[str, Any]],
    val_records: Sequence[Mapping[str, Any]],
    split_by: str,
) -> Dict[str, Any]:
    """Check entire runs first, then the requested generalization unit."""
    if split_by not in ("network", "flow", "episode"):
        raise ValueError("split_by must be network, flow, or episode")
    train_episodes = {_group(record, "episode") for record in train_records}
    val_episodes = {_group(record, "episode") for record in val_records}
    overlap = train_episodes & val_episodes
    if overlap:
        raise ValueError("train/val share simulator episodes: {}".format(sorted(overlap)[:5]))
    train_groups = {_group(record, split_by) for record in train_records}
    val_groups = {_group(record, split_by) for record in val_records}
    overlap = train_groups & val_groups
    if overlap:
        raise ValueError("{} split has overlapping groups: {}".format(split_by, sorted(overlap)[:5]))
    return {
        "split_by": split_by,
        "train_groups": [list(group) for group in sorted(train_groups)],
        "val_groups": [list(group) for group in sorted(val_groups)],
        "train_episodes": len(train_episodes),
        "val_episodes": len(val_episodes),
        "train_records": len(train_records),
        "val_records": len(val_records),
        "train_scenarios": len({_scenario(record) for record in train_records}),
        "val_scenarios": len({_scenario(record) for record in val_records}),
    }


def _to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}


@torch.no_grad()
def evaluate(model: UniversalSignalStudent, loader: DataLoader, device: torch.device, temperature: float) -> Dict[str, Any]:
    """Macro-average per-scenario imitation metrics, never traffic reward."""
    model.eval()
    scenarios = defaultdict(lambda: {"kl_sum": 0.0, "count": 0, "correct": 0, "eligible": 0})
    for cpu_batch in loader:
        batch = _to_device(cpu_batch, device)
        logits = model(batch)["logits"]
        target = batch["teacher_target"]
        temperatures = torch.full((logits.shape[0], 1), temperature, device=device, dtype=logits.dtype)
        temperatures[batch["action_only"]] = 1.0
        log_prob = torch.log_softmax(logits / temperatures, dim=-1)
        # Removing padded log-probabilities before multiplication avoids 0*-inf.
        log_prob = log_prob.masked_fill(~batch["phase_mask"], 0.0)
        kl = (target * (target.clamp_min(1e-12).log() - log_prob)).sum(dim=-1)
        kl = (kl * temperatures.squeeze(-1).square()).clamp_min(0.0)
        predictions = logits.argmax(dim=-1)
        hard_targets = batch["hard_target"]
        for index, metadata in enumerate(cpu_batch["metadata"]):
            item = scenarios[_scenario(metadata)]
            item["kl_sum"] += float(kl[index].item())
            item["count"] += 1
            if hard_targets[index].item() >= 0:
                item["eligible"] += 1
                item["correct"] += int(predictions[index].item() == hard_targets[index].item())
    details = []
    for (network, flow), item in sorted(scenarios.items()):
        details.append({
            "network_id": network,
            "flow_id": flow,
            "records": item["count"],
            "teacher_kl": item["kl_sum"] / item["count"],
            "teacher_agreement": item["correct"] / item["eligible"] if item["eligible"] else None,
            "agreement_eligible": item["eligible"],
        })
    agreements = [item["teacher_agreement"] for item in details if item["teacher_agreement"] is not None]
    return {
        "macro_teacher_kl": sum(item["teacher_kl"] for item in details) / len(details),
        "macro_teacher_agreement": sum(agreements) / len(agreements) if agreements else None,
        "agreement_eligible": sum(item["agreement_eligible"] for item in details),
        "scenarios": details,
    }


def _write_json(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8") as output:
        json.dump(value, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")


def _synthetic_records(seed: int, networks: Sequence[str]) -> List[Dict[str, Any]]:
    """Fake, learnable pressure labels; these are not RL or CityFlow results."""
    rng = np.random.default_rng(seed)
    records = []
    for network in networks:
        for flow_index in range(2):
            for decision in range(16):
                m = int(rng.choice([4, 6, 8, 10]))
                p = int(rng.integers(2, min(m, 5) + 1))
                h = int(rng.integers(1, 5))
                states = rng.uniform(0.0, 1.0, (h, m, 8)).astype(np.float32)
                static = rng.uniform(0.0, 1.0, (m, 4)).astype(np.float32)
                incidence = np.zeros((p, m), dtype=np.float32)
                for phase in range(p):
                    served = rng.choice(m, size=int(rng.integers(1, max(2, m // 2) + 1)), replace=False)
                    incidence[phase, served] = 1.0
                # Changing candidate order checks that array position is not a
                # fixed action meaning shared by different intersections.
                permutation = rng.permutation(p)
                incidence = incidence[permutation]
                phase_ids = (11 + 3 * permutation).tolist()
                legal = np.ones(p, dtype=bool)
                if p > 2 and decision % 4 == 0:
                    legal[-1] = False
                states[:, :, 0] = incidence[0]
                states[:, :, 7] = rng.integers(0, 2, m)
                pressure = states[-1, :, 1] - states[-1, :, 2]
                q_values = 3.0 * ((incidence @ pressure) / incidence.sum(axis=1))
                noisy_values = q_values + rng.normal(0, 0.25, p)
                records.append({
                    "feature_schema": FEATURE_SCHEMA,
                    "network_id": network,
                    "flow_id": "synthetic_flow_{}".format(flow_index),
                    "episode_id": "synthetic_run_0",
                    "intersection_id": "synthetic_junction_{}".format(decision),
                    "step": decision,
                    "states": states.tolist(),
                    "movement_static": static.tolist(),
                    "phase_movements": incidence.tolist(),
                    "phase_mask": legal.tolist(),
                    "phase_ids": phase_ids,
                    "topology": rng.uniform(0, 1, 7).tolist(),
                    "context": rng.uniform(0, 1, 2).tolist(),
                    "synthetic": True,
                    "teachers": [
                        {"id": "synthetic_pressure_rule", "kind": "q", "values": q_values.tolist(),
                         "quality": 0.9, "scale": 1.0, "phase_ids": phase_ids,
                         "quality_source": "synthetic demo constant; not simulator validation"},
                        {"id": "synthetic_noisy_rule", "kind": "q", "values": noisy_values.tolist(),
                         "quality": 0.5, "scale": 1.0, "phase_ids": phase_ids,
                         "quality_source": "synthetic demo constant; not simulator validation"},
                    ],
                })
    return records


def _write_jsonl(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", help="training JSONL file")
    parser.add_argument("--val", help="held-out validation JSONL file")
    parser.add_argument("--output", required=True, help="new or empty directory for checkpoint and metrics")
    parser.add_argument("--demo", action="store_true", help="generate explicitly synthetic data; does not evaluate traffic control")
    parser.add_argument("--split-by", choices=("network", "flow", "episode"), default="network")
    parser.add_argument("--epochs", type=int, default=None, help="default: 3 for demo, 20 for real data")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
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
    parser.add_argument("--save-every", type=int, default=0,
                        help="save a periodic checkpoint every N epochs; 0 disables periodic saving")
    parser.add_argument("--keep-every", type=int, default=100,
                        help="at each N-epoch milestone retain only periodic multiples of N; best.pt is always retained")
    parser.add_argument("--streaming", action="store_true",
                        help="index JSONL on disk instead of expanding the entire dataset in RAM")
    return parser


def main(argv: Sequence[str] = None) -> Dict[str, Any]:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.demo and (args.train or args.val):
        parser.error("--demo generates its own data; omit --train and --val")
    if not args.demo and (not args.train or not args.val):
        parser.error("provide both --train and --val, or use --demo")
    args.epochs = args.epochs if args.epochs is not None else (3 if args.demo else 20)
    for key in ("epochs", "batch_size", "threads", "d_model", "nhead", "spatial_layers", "temporal_layers"):
        if getattr(args, key) < 1:
            parser.error("--{} must be positive".format(key.replace("_", "-")))
    for key in ("temperature", "quality_temperature", "learning_rate"):
        value = getattr(args, key)
        if not math.isfinite(value) or value <= 0:
            parser.error("--{} must be positive and finite".format(key.replace("_", "-")))
    for key in ("weight_decay", "ce_weight"):
        value = getattr(args, key)
        if not math.isfinite(value) or value < 0:
            parser.error("--{} must be nonnegative and finite".format(key.replace("_", "-")))
    if not 0 <= args.hard_margin <= 1 or not 0 <= args.dropout < 1:
        parser.error("hard margin must be in [0,1], and dropout in [0,1)")
    if args.d_model % args.nhead:
        parser.error("--d-model must be divisible by --nhead")
    try:
        validate_schedule(args.save_every, args.keep_every)
    except ValueError as error:
        parser.error(str(error))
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
        print("SYNTHETIC DEMO: rule-generated labels; no RL checkpoints, simulator runs, or traffic-performance claims.", flush=True)

    dataset_class = IndexedJSONLRecordDataset if args.streaming else JSONLRecordDataset
    train_data = dataset_class(args.train)
    val_data = dataset_class(args.val)
    train_records = train_data.metadata if args.streaming else train_data.records
    val_records = val_data.metadata if args.streaming else val_data.records
    split_summary = check_split(train_records, val_records, args.split_by)
    collate = partial(collate_records, temperature=args.temperature, teacher_mode=args.teacher_mode,
                      quality_temperature=args.quality_temperature, hard_margin=args.hard_margin)
    scenario_sizes = Counter(_scenario(record) for record in train_records)
    weights = torch.tensor([1.0 / scenario_sizes[_scenario(record)] for record in train_records], dtype=torch.double)
    generator = torch.Generator().manual_seed(args.seed)
    sampler = WeightedRandomSampler(weights, num_samples=len(train_data), replacement=True, generator=generator)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, sampler=sampler, collate_fn=collate, num_workers=0)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False, collate_fn=collate, num_workers=0)

    model_config = ModelConfig(d_model=args.d_model, nhead=args.nhead, spatial_layers=args.spatial_layers,
                               temporal_layers=args.temporal_layers, dropout=args.dropout)
    model = UniversalSignalStudent(model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    periodic = PeriodicCheckpoints(output, args.save_every, args.keep_every)
    from dataclasses import asdict

    loss_config = {"temperature": args.temperature, "ce_weight": args.ce_weight,
                   "teacher_mode": args.teacher_mode, "quality_temperature": args.quality_temperature,
                   "hard_margin": args.hard_margin}
    run_config = dict(vars(args))
    run_config.update({"torch_version": str(torch.__version__), "numpy_version": str(np.__version__),
                       "split": split_summary, "feature_schema": FEATURE_SCHEMA,
                       "feature_layout": FEATURE_LAYOUT,
                       "model_config": asdict(model_config), "loss_config": loss_config,
                       "checkpoint_schedule": periodic.schedule(),
                       "sampling": "inverse network-flow scenario size, with replacement",
                       "dataset_loading": "disk-indexed JSONL" if args.streaming else "eager JSONL",
                       "selection_metric": "validation macro scenario teacher KL; not traffic performance"})
    _write_json(output / "config.json", run_config)
    initial = evaluate(model, val_loader, device, args.temperature)
    history = []
    best_kl = float("inf")
    best_epoch = None
    for epoch in range(1, args.epochs + 1):
        epoch_started = time.perf_counter()
        model.train()
        loss_sum = 0.0
        samples = 0
        for cpu_batch in train_loader:
            batch = _to_device(cpu_batch, device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch)["logits"]
            losses = distillation_loss(logits, batch["teacher_target"], batch["phase_mask"],
                                       hard_target=batch["hard_target"], temperature=args.temperature,
                                       ce_weight=args.ce_weight, action_only=batch["action_only"])
            if not torch.isfinite(losses["loss"]):
                raise RuntimeError("nonfinite loss at epoch {}".format(epoch))
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()
            count = logits.shape[0]
            loss_sum += float(losses["loss"].item()) * count
            samples += count
        validation = evaluate(model, val_loader, device, args.temperature)
        metric = validation["macro_teacher_kl"]
        if not math.isfinite(metric):
            raise RuntimeError("nonfinite validation KL at epoch {}".format(epoch))
        checkpoint = {"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                      "model_config": asdict(model_config), "loss_config": loss_config,
                      "feature_schema": FEATURE_SCHEMA, "run_config": run_config,
                      "epoch": epoch, "validation": validation}
        if metric < best_kl:
            best_kl = metric
            best_epoch = epoch
            atomic_torch_save(checkpoint, output / "best.pt", replace=True)
        checkpoint_event = periodic.save(epoch, checkpoint)
        row = {"epoch": epoch, "train_loss": loss_sum / samples, "validation": validation,
               "elapsed_seconds": time.perf_counter() - epoch_started}
        if checkpoint_event is not None:
            row["periodic_checkpoint"] = checkpoint_event
        history.append(row)
        summary = {"synthetic": args.demo, "initial_validation": initial, "best_epoch": best_epoch,
                   "best_macro_teacher_kl": best_kl, "history": history,
                   "checkpoint_retention": periodic.snapshot(),
                   "interpretation": "Imitation metrics only; evaluate the closed-loop controller in held-out traffic simulations."}
        _write_json(output / "metrics.json", summary)
        agreement = validation["macro_teacher_agreement"]
        agreement_text = "n/a (no unambiguous labels)" if agreement is None else "{:.3f}".format(agreement)
        print("epoch={} train_loss={:.6f} val_macro_teacher_kl={:.6f} val_teacher_agreement={} elapsed_seconds={:.3f}".format(
            epoch, loss_sum / samples, metric, agreement_text, row["elapsed_seconds"]), flush=True)
    print("Saved best checkpoint: {}".format(output / "best.pt"), flush=True)
    return summary


if __name__ == "__main__":
    main()
