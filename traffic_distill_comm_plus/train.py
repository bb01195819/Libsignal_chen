"""Train a shared supervised student; no traffic simulator is launched.

Example (synthetic labels, solely a plumbing check)::

    python -m traffic_distill_comm_plus.train --demo --output /tmp/distill-demo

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

from . import BASE_FEATURE_SCHEMA, FEATURE_SCHEMA
from .data import FEATURE_LAYOUT, GraphJSONLDataset, collate_graphs
from .model import CommunicationConfig, CommunicationStudent
from .training_utils import (auxiliary_weight, enhanced_distillation_loss,
                             graph_distillation_loss, learning_rate_multiplier)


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
def evaluate(model: CommunicationStudent, loader: DataLoader, device: torch.device, temperature: float) -> Dict[str, Any]:
    """Average junctions -> snapshots -> scenarios; never report traffic reward."""
    model.eval()
    scenarios = defaultdict(lambda: {"kl_sum": 0.0, "count": 0, "agreement_sum": 0.0,
                                     "agreement_graphs": 0, "eligible": 0, "junctions": 0})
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
        for graph, metadata in enumerate(cpu_batch["graph_metadata"]):
            selected = batch["graph_index"] == graph
            item = scenarios[_scenario(metadata)]
            item["kl_sum"] += float(kl[selected].mean().item())
            item["count"] += 1
            item["junctions"] += int(selected.sum().item())
            eligible = selected & (hard_targets >= 0)
            eligible_count = int(eligible.sum().item())
            if eligible_count:
                item["eligible"] += eligible_count
                item["agreement_graphs"] += 1
                item["agreement_sum"] += float((predictions[eligible] == hard_targets[eligible]).float().mean().item())
    details = []
    for (network, flow), item in sorted(scenarios.items()):
        details.append({
            "network_id": network,
            "flow_id": flow,
            "graph_snapshots": item["count"],
            "junction_decisions": item["junctions"],
            "teacher_kl": item["kl_sum"] / item["count"],
            "teacher_agreement": item["agreement_sum"] / item["agreement_graphs"] if item["agreement_graphs"] else None,
            "agreement_eligible": item["eligible"],
        })
    agreements = [item["teacher_agreement"] for item in details if item["teacher_agreement"] is not None]
    if not details:
        raise ValueError("cannot evaluate an empty graph dataset")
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
    """Synthetic chain graphs with labels that explicitly depend on neighbors.

    Each chain connection has one shared lane, served by phase 0 at both ends.
    Candidate phase IDs/topology stay fixed throughout a network's episodes.
    This is a runnable data-pipeline check, not evidence of RL imitation or
    improved traffic control.
    """
    rng = np.random.default_rng(seed)
    records = []
    for network_index, network in enumerate(networks):
        node_count = 3 + network_index % 3
        phase_counts = [2 + node % 2 for node in range(node_count)]
        for flow_index in range(2):
            for decision in range(12):
                nodes, q_values = [], []
                for node_index, p in enumerate(phase_counts):
                    m = p * 2
                    h = int(rng.integers(1, 5))
                    states = rng.uniform(0.0, 1.0, (h, m, 8)).astype(np.float32)
                    incidence = np.zeros((p, m), dtype=np.float32)
                    for phase in range(p):
                        incidence[phase, 2 * phase:2 * phase + 2] = 1
                    actual = decision % p
                    states[:, :, 0] = incidence[actual]
                    states[:, :, 7] = float(node_index < node_count - 1)
                    phase_ids = [11 + 3 * phase for phase in range(p)]
                    legal = [True] * p
                    if p > 2 and decision % 4 == 0:
                        legal[-1] = False
                    pressure = states[-1, :, 1] - states[-1, :, 2]
                    q_values.append(incidence @ pressure / incidence.sum(axis=1))
                    nodes.append({
                        "feature_schema": BASE_FEATURE_SCHEMA,
                        "intersection_id": "synthetic_junction_{}".format(node_index),
                        "states": states.tolist(),
                        "movement_static": np.tile([1.0, 1.0, 1.0, 1.0], (m, 1)).tolist(),
                        "phase_movements": incidence.tolist(),
                        "phase_mask": legal,
                        "phase_ids": phase_ids,
                        "topology": [1.0, 1.0, m / 10.0, m / 20.0, 1.0, 1.0, m / 10.0],
                        "context": [decision % 3 / 6.0, 1.0],
                        "metadata": {"actual_simulator_phase": phase_ids[actual],
                                     "simulator_time": decision * 10},
                    })
                edges = []
                for source in range(node_count - 1):
                    target = source + 1
                    # Releasing into a blocked neighbor is discouraged; a
                    # neighbor's approaching cars increase the receiving phase.
                    source_latest = np.asarray(nodes[source]["states"][-1])
                    target_latest = np.asarray(nodes[target]["states"][-1])
                    q_values[source][0] -= 2.0 * target_latest[:, 1].mean()
                    q_values[target][0] += 2.0 * source_latest[:, 3].mean()
                    for source_phase in range(phase_counts[source]):
                        for target_phase in range(phase_counts[target]):
                            release = float(source_phase == 0)
                            drain = float(target_phase == 0)
                            if release == drain == 0:
                                continue
                            edges.append({
                                "source": source, "target": target,
                                "source_phase": source_phase, "target_phase": target_phase,
                                "features": [release, drain, release * drain, 1.0, 1.0, 0.1,
                                             float(target_latest[0, 5]), float(target_latest[0, 1])],
                                "lanes": ["synthetic_link_{}_0".format(source)],
                            })
                for node, values in zip(nodes, q_values):
                    node["teachers"] = [{
                        "id": "synthetic_neighbor_pressure_rule", "kind": "q",
                        "values": values.tolist(), "quality": 1.0, "scale": 1.0,
                        "phase_ids": node["phase_ids"],
                        "quality_source": "synthetic demo constant; not simulator validation",
                    }]
                records.append({
                    "feature_schema": FEATURE_SCHEMA, "network_id": network,
                    "flow_id": "synthetic_flow_{}".format(flow_index),
                    "episode_id": "synthetic_run_0", "step": decision,
                    "nodes": nodes, "edges": edges, "synthetic": True,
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
    parser.add_argument("--batch-size", type=int, default=4, help="whole graph snapshots per batch")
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
    parser.add_argument("--phase-layers", type=int, default=1)
    parser.add_argument("--communication-rounds", type=int, default=1)
    parser.add_argument("--no-communication", action="store_true", help="matched local-backbone ablation")
    parser.add_argument("--no-heuristic", action="store_true", help="disable learned pressure/spillback logit prior")
    parser.add_argument("--legacy-communication", action="store_true", help="use original post-normalized communication instead of identity-initialized residual")
    parser.add_argument("--heuristic-initial-scale", type=float, default=0.1)
    parser.add_argument("--spillback-weight", type=float, default=0.5)
    parser.add_argument("--no-auxiliary-distillation", action="store_true", help="disable local-head supervision (also disabled by --no-communication)")
    parser.add_argument("--auxiliary-weight-start", type=float, default=0.3)
    parser.add_argument("--auxiliary-weight-end", type=float, default=0.0,
                        help="default zero avoids a permanent local-only constraint on neighbor-dependent decisions")
    parser.add_argument("--no-lr-schedule", action="store_true", help="use the same constant learning rate as the original trainer")
    parser.add_argument("--warmup-fraction", type=float, default=0.1)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    return parser


def main(argv: Sequence[str] = None) -> Dict[str, Any]:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.demo and (args.train or args.val):
        parser.error("--demo generates its own data; omit --train and --val")
    if not args.demo and (not args.train or not args.val):
        parser.error("provide both --train and --val, or use --demo")
    args.epochs = args.epochs if args.epochs is not None else (3 if args.demo else 20)
    for key in ("epochs", "batch_size", "threads", "d_model", "nhead", "spatial_layers", "temporal_layers", "phase_layers", "communication_rounds"):
        if getattr(args, key) < 1:
            parser.error("--{} must be positive".format(key.replace("_", "-")))
    for key in ("temperature", "quality_temperature", "learning_rate"):
        value = getattr(args, key)
        if not math.isfinite(value) or value <= 0:
            parser.error("--{} must be positive and finite".format(key.replace("_", "-")))
    for key in ("weight_decay", "ce_weight", "spillback_weight", "auxiliary_weight_start", "auxiliary_weight_end"):
        value = getattr(args, key)
        if not math.isfinite(value) or value < 0:
            parser.error("--{} must be nonnegative and finite".format(key.replace("_", "-")))
    if not 0 <= args.hard_margin <= 1 or not 0 <= args.dropout < 1:
        parser.error("hard margin must be in [0,1], and dropout in [0,1)")
    if args.d_model % args.nhead:
        parser.error("--d-model must be divisible by --nhead")
    if not math.isfinite(args.heuristic_initial_scale) or not abs(args.heuristic_initial_scale) < 2:
        parser.error("--heuristic-initial-scale must be finite and strictly between -2 and 2")
    if not math.isfinite(args.warmup_fraction) or not 0 <= args.warmup_fraction < 1:
        parser.error("--warmup-fraction must be finite and in [0, 1)")
    if not math.isfinite(args.min_lr_ratio) or not 0 < args.min_lr_ratio <= 1:
        parser.error("--min-lr-ratio must be finite and in (0, 1]")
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

    train_data = GraphJSONLDataset(args.train)
    val_data = GraphJSONLDataset(args.val)
    split_summary = check_split(train_data.records, val_data.records, args.split_by)
    collate = partial(collate_graphs, temperature=args.temperature, teacher_mode=args.teacher_mode,
                      quality_temperature=args.quality_temperature, hard_margin=args.hard_margin)
    scenario_sizes = Counter(_scenario(record) for record in train_data.records)
    weights = torch.tensor([1.0 / scenario_sizes[_scenario(record)] for record in train_data.records], dtype=torch.double)
    generator = torch.Generator().manual_seed(args.seed)
    sampler = WeightedRandomSampler(weights, num_samples=len(train_data), replacement=True, generator=generator)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, sampler=sampler, collate_fn=collate, num_workers=0)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False, collate_fn=collate, num_workers=0)

    model_config = CommunicationConfig(d_model=args.d_model, nhead=args.nhead, spatial_layers=args.spatial_layers,
                               temporal_layers=args.temporal_layers, phase_layers=args.phase_layers,
                               dropout=args.dropout, communication_rounds=args.communication_rounds,
                               communication_enabled=not args.no_communication,
                               heuristic_enabled=not args.no_heuristic,
                               residual_communication=not args.legacy_communication,
                               heuristic_initial_scale=args.heuristic_initial_scale,
                               spillback_weight=args.spillback_weight)
    model = CommunicationStudent(model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    from dataclasses import asdict

    auxiliary_enabled = not (args.no_auxiliary_distillation or args.no_communication)
    effective_auxiliary_start = args.auxiliary_weight_start if auxiliary_enabled else 0.0
    effective_auxiliary_end = args.auxiliary_weight_end if auxiliary_enabled else 0.0
    total_steps = args.epochs * len(train_loader)
    loss_config = {"temperature": args.temperature, "ce_weight": args.ce_weight,
                   "teacher_mode": args.teacher_mode, "quality_temperature": args.quality_temperature,
                   "hard_margin": args.hard_margin,
                   "auxiliary_weight_start": effective_auxiliary_start,
                   "auxiliary_weight_end": effective_auxiliary_end,
                   "auxiliary_schedule": "linear by optimizer update; same teacher target on local head"}
    schedule_config = {"enabled": not args.no_lr_schedule, "total_steps": total_steps,
                       "warmup_fraction": args.warmup_fraction, "min_lr_ratio": args.min_lr_ratio,
                       "base_learning_rate": args.learning_rate,
                       "step_semantics": "zero-based optimizer update, applied before optimizer.step"}
    run_config = dict(vars(args))
    run_config.update({"torch_version": str(torch.__version__), "numpy_version": str(np.__version__),
                       "split": split_summary, "feature_schema": FEATURE_SCHEMA,
                       "feature_layout": FEATURE_LAYOUT,
                       "model_config": asdict(model_config), "loss_config": loss_config,
                       "schedule_config": schedule_config,
                       "model_variant": "phase_comm_plus_v1",
                       "sampling": "inverse network-flow scenario snapshot count, with replacement",
                       "loss_reduction": "junction mean within each graph, then graph mean",
                       "selection_metric": "validation macro scenario teacher KL; not traffic performance"})
    _write_json(output / "config.json", run_config)
    initial = evaluate(model, val_loader, device, args.temperature)
    history = []
    best_kl = float("inf")
    best_epoch = None
    global_step = 0
    training_started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        epoch_started = time.perf_counter()
        model.train()
        component_sums = defaultdict(float)
        learning_rates, auxiliary_coefficients = [], []
        samples = 0
        for cpu_batch in train_loader:
            batch = _to_device(cpu_batch, device)
            multiplier = (1.0 if args.no_lr_schedule else learning_rate_multiplier(
                global_step, total_steps, args.warmup_fraction, args.min_lr_ratio))
            current_lr = args.learning_rate * multiplier
            for group in optimizer.param_groups:
                group["lr"] = current_lr
            coefficient = auxiliary_weight(global_step, total_steps,
                                           effective_auxiliary_start, effective_auxiliary_end)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(batch)
            losses = enhanced_distillation_loss(outputs, batch, auxiliary_coefficient=coefficient,
                                               temperature=args.temperature, ce_weight=args.ce_weight)
            if not torch.isfinite(losses["loss"]):
                raise RuntimeError("nonfinite loss at epoch {}".format(epoch))
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()
            global_step += 1
            count = len(batch["graph_metadata"])
            for name, value in losses.items():
                component_sums[name] += float(value.item()) * count
            learning_rates.append(current_lr)
            auxiliary_coefficients.append(coefficient)
            samples += count
        train_seconds = time.perf_counter() - epoch_started
        validation = evaluate(model, val_loader, device, args.temperature)
        metric = validation["macro_teacher_kl"]
        if not math.isfinite(metric):
            raise RuntimeError("nonfinite validation KL at epoch {}".format(epoch))
        row = {"epoch": epoch, "global_step": global_step, "validation": validation,
               "train_seconds": train_seconds, "epoch_seconds": time.perf_counter() - epoch_started,
               "elapsed_seconds": time.perf_counter() - training_started,
               "learning_rate_first": learning_rates[0], "learning_rate_last": learning_rates[-1],
               "learning_rate_mean": sum(learning_rates) / len(learning_rates),
               "auxiliary_weight_first": auxiliary_coefficients[0],
               "auxiliary_weight_last": auxiliary_coefficients[-1],
               "auxiliary_weight_mean": sum(auxiliary_coefficients) / len(auxiliary_coefficients),
               "heuristic_scale": float((2 * model.heuristic_scale.detach().tanh()).item()) if model.config.heuristic_enabled else 0.0,
               "communication_scales": (model.communication_scale.detach().tanh().cpu().tolist()
                                          if model.config.residual_communication else [1.0] * args.communication_rounds)
                                         if model.config.communication_enabled else [0.0] * args.communication_rounds}
        row.update({"train_" + name: value / samples for name, value in component_sums.items()})
        history.append(row)
        if metric < best_kl:
            best_kl = metric
            best_epoch = epoch
            torch.save({"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                        "model_config": asdict(model_config), "loss_config": loss_config,
                        "feature_schema": FEATURE_SCHEMA, "run_config": run_config,
                        "model_variant": "phase_comm_plus_v1", "global_step": global_step,
                        "schedule_config": schedule_config,
                        "epoch": epoch, "validation": validation}, output / "best.pt")
        summary = {"synthetic": args.demo, "initial_validation": initial, "best_epoch": best_epoch,
                   "best_macro_teacher_kl": best_kl, "history": history, "global_step": global_step,
                   "elapsed_seconds": time.perf_counter() - training_started,
                   "interpretation": "Imitation metrics only; evaluate the closed-loop controller in held-out traffic simulations."}
        _write_json(output / "metrics.json", summary)
        agreement = validation["macro_teacher_agreement"]
        agreement_text = "n/a (no unambiguous labels)" if agreement is None else "{:.3f}".format(agreement)
        print("epoch={} train_loss={:.6f} main_loss={:.6f} auxiliary={:.4f} lr={:.7f} "
              "val_macro_teacher_kl={:.6f} val_teacher_agreement={} elapsed={:.2f}s".format(
                  epoch, row["train_loss"], row["train_main_loss"], auxiliary_coefficients[-1],
                  learning_rates[-1], metric, agreement_text, row["elapsed_seconds"]), flush=True)
    print("Saved best checkpoint: {}".format(output / "best.pt"), flush=True)
    return summary


if __name__ == "__main__":
    main()
