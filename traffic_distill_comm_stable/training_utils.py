"""Optimization utilities for stable phase-communication distillation."""

from collections import defaultdict
from contextlib import contextmanager
import math
import random
from typing import Any, Dict, Iterable, Iterator, Mapping, Sequence, Tuple

import torch
from torch.utils.data import Sampler


def _scenario(record: Mapping[str, Any]) -> Tuple[str, str]:
    return str(record["network_id"]), str(record["flow_id"])


class ScenarioRoundRobinSampler(Sampler[int]):
    """Shuffle within scenarios, then interleave them without replacement.

    Every snapshot appears exactly once per epoch.  Interleaving prevents long
    runs of one network/flow while preserving the dataset's scenario counts.
    ``set_epoch`` makes ordering deterministic and independently reproducible.
    """

    def __init__(self, records: Sequence[Mapping[str, Any]], seed: int = 0):
        if not records:
            raise ValueError("round-robin sampling needs at least one record")
        self.seed = int(seed)
        self.epoch = 0
        groups = defaultdict(list)
        for index, record in enumerate(records):
            groups[_scenario(record)].append(index)
        self.groups = {key: tuple(indices) for key, indices in sorted(groups.items())}

    def set_epoch(self, epoch: int) -> None:
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError("epoch must be a nonnegative integer")
        self.epoch = epoch

    def __iter__(self) -> Iterator[int]:
        rng = random.Random(self.seed + self.epoch)
        queues = {}
        for key, original in self.groups.items():
            values = list(original)
            rng.shuffle(values)
            queues[key] = values
        keys = list(queues)
        rng.shuffle(keys)
        offsets = {key: 0 for key in keys}
        remaining = len(self)
        while remaining:
            emitted = False
            for key in keys:
                offset = offsets[key]
                if offset < len(queues[key]):
                    yield queues[key][offset]
                    offsets[key] = offset + 1
                    remaining -= 1
                    emitted = True
            if not emitted:
                raise RuntimeError("round-robin sampler lost track of records")

    def __len__(self) -> int:
        return sum(len(indices) for indices in self.groups.values())


def smooth_action_targets(
    teacher_target: torch.Tensor,
    phase_mask: torch.Tensor,
    action_only: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    """Apply legal-action uniform label smoothing only to hard-action rows.

    Validation targets stay untouched.  A one-action state is unchanged.  The
    convex mixture also remains valid if multiple action teachers were mixed.
    """

    if not math.isfinite(epsilon) or not 0 <= epsilon < 1:
        raise ValueError("label-smoothing epsilon must be in [0, 1)")
    if teacher_target.ndim != 2 or phase_mask.shape != teacher_target.shape:
        raise ValueError("teacher_target and phase_mask must share [nodes, phases]")
    if action_only.shape != teacher_target.shape[:1]:
        raise ValueError("action_only must have one entry per node")
    if epsilon == 0 or not action_only.any():
        return teacher_target
    mask = phase_mask.bool()
    legal_count = mask.sum(-1, keepdim=True)
    if not (legal_count > 0).all():
        raise ValueError("every node needs at least one legal phase")
    uniform = mask.to(teacher_target.dtype) / legal_count.to(teacher_target.dtype)
    result = teacher_target.clone()
    selected = action_only.bool()
    result[selected] = (1.0 - epsilon) * result[selected] + epsilon * uniform[selected]
    result = result.masked_fill(~mask, 0.0)
    return result


class ExponentialMovingAverage:
    """EMA over parameters and floating buffers, with safe eval swapping."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.995):
        if not math.isfinite(decay) or not 0 <= decay < 1:
            raise ValueError("EMA decay must be in [0, 1)")
        self.decay = float(decay)
        self.shadow = {name: value.detach().clone() for name, value in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        current = model.state_dict()
        if current.keys() != self.shadow.keys():
            raise ValueError("EMA model structure changed")
        for name, value in current.items():
            shadow = self.shadow[name]
            if torch.is_floating_point(shadow) or torch.is_complex(shadow):
                shadow.mul_(self.decay).add_(value.detach(), alpha=1.0 - self.decay)
            else:
                shadow.copy_(value.detach())

    def state_dict(self) -> Dict[str, Any]:
        return {
            "decay": self.decay,
            "shadow": {name: value.detach().clone() for name, value in self.shadow.items()},
        }

    def model_state_dict(self) -> Dict[str, torch.Tensor]:
        return {name: value.detach().clone() for name, value in self.shadow.items()}

    @contextmanager
    def average_parameters(self, model: torch.nn.Module) -> Iterable[None]:
        backup = {name: value.detach().clone() for name, value in model.state_dict().items()}
        model.load_state_dict(self.shadow, strict=True)
        try:
            yield
        finally:
            model.load_state_dict(backup, strict=True)


def scenario_loss_baselines(validation: Mapping[str, Any]) -> Dict[Tuple[str, str], float]:
    """Capture each scenario's initial loss for within-run normalization."""

    details = validation.get("scenarios", [])
    if not details:
        raise ValueError("scenario baselines need at least one scenario")
    result = {}
    for item in details:
        key = str(item["network_id"]), str(item["flow_id"])
        value = float(item["teacher_kl"])
        if key in result or not math.isfinite(value) or value < 0:
            raise ValueError("scenario baseline keys must be unique with finite nonnegative losses")
        result[key] = value
    return result


def add_robust_validation_metrics(
    validation: Mapping[str, Any], worst_weight: float,
    baselines: Mapping[Tuple[str, str], float],
) -> Dict[str, Any]:
    """Add raw diagnostics and an initial-baseline-normalized robust score.

    Raw NLL/KL is not directly comparable across scenarios with different
    legal phase counts.  Dividing each scenario by its own initial-validation
    loss makes scheduler/early-stop selection depend on relative learning
    progress while retaining the historical raw macro and worst metrics.
    """

    if not math.isfinite(worst_weight) or worst_weight < 0:
        raise ValueError("worst-scenario weight must be finite and nonnegative")
    details = validation.get("scenarios", [])
    if not details:
        raise ValueError("robust validation needs at least one scenario")
    losses = torch.tensor([float(item["teacher_kl"]) for item in details], dtype=torch.float64)
    if not torch.isfinite(losses).all():
        raise ValueError("scenario validation losses must be finite")
    keys = [(str(item["network_id"]), str(item["flow_id"])) for item in details]
    if set(keys) != set(baselines):
        raise ValueError("validation scenarios do not match initial-loss baselines")
    baseline_values = torch.tensor([float(baselines[key]) for key in keys], dtype=torch.float64)
    if not torch.isfinite(baseline_values).all() or (baseline_values < 0).any():
        raise ValueError("scenario baselines must be finite and nonnegative")
    baseline_values = baseline_values.clamp_min(1e-6)
    ratios = losses / baseline_values
    result = dict(validation)
    worst_index = int(losses.argmax().item())
    worst = details[worst_index]
    normalized_worst_index = int(ratios.argmax().item())
    normalized_worst = details[normalized_worst_index]
    macro_ratio = float(ratios.mean().item())
    worst_ratio = float(ratios[normalized_worst_index].item())
    result.update({
        "worst_scenario_teacher_kl": float(losses[worst_index].item()),
        "worst_scenario": {"network_id": worst["network_id"], "flow_id": worst["flow_id"]},
        "scenario_teacher_kl_std": float(losses.std(unbiased=False).item()),
        "macro_initial_loss_ratio": macro_ratio,
        "worst_initial_loss_ratio": worst_ratio,
        "worst_normalized_scenario": {
            "network_id": normalized_worst["network_id"], "flow_id": normalized_worst["flow_id"]
        },
        "robust_selection_score": macro_ratio + worst_weight * worst_ratio,
        "robust_selection_formula": (
            "mean(scenario_KL / initial_scenario_KL) + {} * "
            "max(scenario_KL / initial_scenario_KL)"
        ).format(worst_weight),
    })
    return result


class EarlyStopper:
    """Patience counter using a relative, not scale-dependent, improvement."""

    def __init__(self, patience: int, minimum_epochs: int, relative_delta: float):
        if isinstance(patience, bool) or not isinstance(patience, int) or patience < 0:
            raise ValueError("patience must be a nonnegative integer")
        if isinstance(minimum_epochs, bool) or not isinstance(minimum_epochs, int) or minimum_epochs < 1:
            raise ValueError("minimum_epochs must be a positive integer")
        if not math.isfinite(relative_delta) or not 0 <= relative_delta < 1:
            raise ValueError("relative_delta must be in [0, 1)")
        self.patience = patience
        self.minimum_epochs = minimum_epochs
        self.relative_delta = float(relative_delta)
        self.reference_best = float("inf")
        self.bad_epochs = 0

    def update(self, score: float, epoch: int) -> bool:
        if not math.isfinite(score):
            raise ValueError("early-stopping score must be finite")
        threshold = self.reference_best * (1.0 - self.relative_delta)
        if not math.isfinite(self.reference_best) or score < threshold:
            self.reference_best = score
            self.bad_epochs = 0
        elif epoch >= self.minimum_epochs:
            self.bad_epochs += 1
        else:
            # The minimum-epoch window establishes a useful reference but
            # must not consume patience before stopping is allowed to begin.
            self.bad_epochs = 0
        return bool(self.patience and epoch >= self.minimum_epochs and self.bad_epochs >= self.patience)


def optimizer_parameter_groups(model: torch.nn.Module, weight_decay: float):
    """Exclude biases and normalization/scale vectors from AdamW decay."""

    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.ndim <= 1 or name.endswith(".bias"):
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
