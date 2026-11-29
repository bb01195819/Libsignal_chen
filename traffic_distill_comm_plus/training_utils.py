"""Optional optimization aids with the original graph-balanced imitation loss.

The auxiliary head sees the same labels, not new or privileged information.
Learning-rate and auxiliary schedules are indexed by actual optimizer updates,
including the first update; there is no scheduler.step ordering ambiguity.
"""

import math
from typing import Dict, Mapping

import torch

from .losses import distillation_loss


def _check_step(step: int, total_steps: int) -> None:
    if (isinstance(total_steps, bool) or not isinstance(total_steps, int)
            or total_steps < 1 or isinstance(step, bool)
            or not isinstance(step, int) or not 0 <= step < total_steps):
        raise ValueError("step must be an integer in [0, total_steps), with positive total_steps")


def auxiliary_weight(step: int, total_steps: int, start: float = 0.3,
                     end: float = 0.0) -> float:
    """Linear coefficient; a one-update run uses the initial coefficient."""
    _check_step(step, total_steps)
    if any(not math.isfinite(value) or value < 0 for value in (start, end)):
        raise ValueError("auxiliary weights must be finite and nonnegative")
    progress = step / max(total_steps - 1, 1)
    return start + progress * (end - start)


def learning_rate_multiplier(step: int, total_steps: int,
                             warmup_fraction: float = 0.1,
                             min_ratio: float = 0.1) -> float:
    """Linear warmup followed by cosine decay, reaching min_ratio on last step.

    Warmup contains ceil(total_steps * warmup_fraction) updates, capped at
    total_steps - 1 so the decay always has an update. With no warmup the
    first update uses the full learning rate. A one-update run also uses the
    full learning rate, rather than decaying before learning anything.
    """
    _check_step(step, total_steps)
    if not math.isfinite(warmup_fraction) or not 0 <= warmup_fraction < 1:
        raise ValueError("warmup_fraction must be finite and in [0, 1)")
    if not math.isfinite(min_ratio) or not 0 < min_ratio <= 1:
        raise ValueError("min_ratio must be finite and in (0, 1]")
    if total_steps == 1:
        return 1.0
    warmup_steps = min(math.ceil(total_steps * warmup_fraction), total_steps - 1)
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    # With warmup the peak was reached on warmup_steps - 1. Otherwise it is
    # the first update. In either case progress reaches exactly one at end.
    peak_step = max(warmup_steps - 1, 0)
    progress = (step - peak_step) / (total_steps - 1 - peak_step)
    return min_ratio + (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress)) / 2.0


def graph_distillation_loss(
    logits: torch.Tensor, teacher_target: torch.Tensor, phase_mask: torch.Tensor,
    graph_index: torch.Tensor, hard_target: torch.Tensor = None,
    temperature: float = 2.0, ce_weight: float = 0.2,
    action_only: torch.Tensor = None,
) -> Dict[str, torch.Tensor]:
    """Average junctions inside each snapshot, then weight snapshots equally."""
    if (graph_index.dtype != torch.long or graph_index.shape != (len(logits),)
            or not len(logits) or (graph_index < 0).any()):
        raise ValueError("graph_index must be a nonempty nonnegative int64 node vector")
    losses = []
    for graph in torch.unique(graph_index, sorted=True):
        selected = graph_index == graph
        losses.append(distillation_loss(
            logits[selected], teacher_target[selected], phase_mask[selected],
            hard_target=hard_target[selected] if hard_target is not None else None,
            temperature=temperature, ce_weight=ce_weight,
            action_only=action_only[selected] if action_only is not None else None,
        ))
    return {key: torch.stack([loss[key] for loss in losses]).mean() for key in losses[0]}


def enhanced_distillation_loss(
    outputs: Mapping[str, torch.Tensor], batch: Mapping[str, torch.Tensor],
    auxiliary_coefficient: float = 0.0, temperature: float = 2.0,
    ce_weight: float = 0.2,
) -> Dict[str, torch.Tensor]:
    """Main KL/CE + coefficient * local KL/CE, with unchanged label semantics.

    A local-only model cannot recover all neighbor-dependent teacher choices.
    Consequently the auxiliary term should decay and can be switched off.
    At coefficient zero it is not evaluated at all: the exact main loss is
    returned, and the auxiliary head neither needs to exist nor gets gradients.
    """
    if not math.isfinite(auxiliary_coefficient) or auxiliary_coefficient < 0:
        raise ValueError("auxiliary_coefficient must be finite and nonnegative")
    arguments = dict(
        teacher_target=batch["teacher_target"], phase_mask=batch["phase_mask"],
        graph_index=batch["graph_index"], hard_target=batch.get("hard_target"),
        temperature=temperature, ce_weight=ce_weight,
        action_only=batch.get("action_only"),
    )
    main = graph_distillation_loss(outputs["logits"], **arguments)
    result = {"main_" + key: value for key, value in main.items()}
    if auxiliary_coefficient == 0:
        result.update({"auxiliary_" + key: main["loss"].new_zeros(()) for key in main})
        result["auxiliary_contribution"] = main["loss"].new_zeros(())
        result["loss"] = main["loss"]
        return result
    auxiliary = graph_distillation_loss(outputs["local_logits"], **arguments)
    result.update({"auxiliary_" + key: value for key, value in auxiliary.items()})
    result["auxiliary_contribution"] = auxiliary_coefficient * auxiliary["loss"]
    result["loss"] = main["loss"] + result["auxiliary_contribution"]
    return result
