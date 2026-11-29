"""Validation-selected teachers and masked policy distillation.

Q magnitudes are not comparable across reward functions. `scale` must be a
fixed, positive teacher calibration scale obtained without target test data.
It is not teacher reliability: `quality` uses common simulation metrics.
"""

import math
from typing import Dict, Tuple

import torch
from torch import Tensor
from torch.nn import functional as F


def _positive(value, name):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(name + " must be finite and positive")
    return value


def build_teacher_target(
    record: dict, temperature: float = 2.0, mode: str = "best",
    quality_temperature: float = 1.0, hard_margin: float = 0.05,
) -> Tuple[Tensor, int]:
    """Return a soft target at temperature T and a gated T=1 pseudo-label.

    All teachers must be queried at THIS state and aligned to THESE phase
    IDs. `best` selects the first maximum-quality teacher (deterministic tie).
    `mixture` averages probabilities after calibration, never raw Q values.
    Choosing a best scenario-level policy is not a per-state rollout oracle.
    """
    temperature = _positive(temperature, "temperature")
    quality_temperature = _positive(quality_temperature, "quality_temperature")
    if mode not in ("best", "mixture"):
        raise ValueError("teacher mode must be best or mixture")
    if not math.isfinite(hard_margin) or not 0 <= hard_margin <= 1:
        raise ValueError("hard_margin must be in [0, 1]")
    mask = torch.as_tensor(record["phase_mask"], dtype=torch.bool)
    phase_ids = record["phase_ids"]
    if mask.ndim != 1 or len(phase_ids) != len(mask) or not mask.any():
        raise ValueError("a teacher target needs at least one legal phase")
    teachers = record.get("teachers", [])
    if not teachers:
        raise ValueError("at least one same-state teacher is required")
    if len({str(t["id"]) for t in teachers}) != len(teachers):
        raise ValueError("teacher IDs must be unique within a sample")
    qualities, soft, unit = [], [], []
    for teacher in teachers:
        if teacher.get("phase_ids") != phase_ids:
            raise ValueError("teacher phase_ids must exactly match sample phase order")
        quality = float(teacher["quality"])
        if not math.isfinite(quality):
            raise ValueError("teacher quality must be finite")
        qualities.append(quality)
        kind = teacher["kind"]
        if kind == "action":
            action = teacher["action"]
            if (isinstance(action, bool) or not isinstance(action, int)
                    or not 0 <= action < len(mask) or not mask[action]):
                raise ValueError("teacher action must be a legal local action index")
            target = F.one_hot(torch.tensor(int(action)), len(mask)).float()
            soft.append(target)
            unit.append(target)
            continue
        values = torch.as_tensor(teacher["values"], dtype=torch.float64)
        if values.shape != mask.shape or not torch.isfinite(values).all():
            raise ValueError("teacher values must be a finite vector aligned with phases")
        if kind == "q":
            scale = _positive(teacher["scale"], "teacher Q calibration scale")
            # Center before scaling; this makes arbitrary Q offsets irrelevant.
            scores = (values - values[mask].mean()) / scale
            if not torch.isfinite(scores[mask]).all():
                raise ValueError("Q calibration produced nonfinite preferences")
            scores = scores.masked_fill(~mask, -torch.inf)
        elif kind == "policy":
            if (values < 0).any() or values[mask].sum() <= 0:
                raise ValueError("policy probabilities must be nonnegative with legal mass")
            # Mask then renormalize. Preserve exact zeros as absent support.
            values = values.masked_fill(~mask, 0)
            values = values / values.sum()
            scores = values.log()
        else:
            raise ValueError("teacher kind must be q, policy or action")
        soft.append(torch.softmax(scores / temperature, -1).float())
        unit.append(torch.softmax(scores, -1).float())
    quality = torch.tensor(qualities, dtype=torch.float64)
    if mode == "best":
        index = int(quality.argmax())
        target, unit_target = soft[index], unit[index]
    else:
        weights = torch.softmax((quality - quality.max()) / quality_temperature, -1).float()
        target = (weights[:, None] * torch.stack(soft)).sum(0)
        unit_target = (weights[:, None] * torch.stack(unit)).sum(0)
    target = target.masked_fill(~mask, 0)
    target = target / target.sum()
    valid_probs = unit_target[mask]
    if len(valid_probs) == 1:
        hard = int(unit_target.argmax())
    else:
        ordered = valid_probs.topk(2).values
        gap = float(ordered[0] - ordered[1])
        hard = int(unit_target.argmax()) if gap > hard_margin else -100
    return target.detach(), hard


def estimate_q_scale(values, masks=None, floor: float = 1e-3) -> float:
    """Fit one teacher's RMS action-centered Q scale on calibration states.

    This accepts a sequence of differently-sized action vectors. Save the
    result with the teacher identity/checkpoint and reuse it for every sample.
    Do not fit on the final held-out network/flow. A single-action state carries
    no action preference and is skipped. `floor` is in teacher reward units.
    """
    floor = _positive(floor, "scale floor")
    if masks is None:
        masks = [None] * len(values)
    if len(masks) != len(values):
        raise ValueError("calibration masks must align with Q samples")
    variances = []
    for row, mask in zip(values, masks):
        row = torch.as_tensor(row, dtype=torch.float64)
        if row.ndim != 1 or not torch.isfinite(row).all():
            raise ValueError("calibration Q samples must be finite vectors")
        if mask is not None:
            mask = torch.as_tensor(mask, dtype=torch.bool)
            if mask.shape != row.shape:
                raise ValueError("calibration mask shape mismatch")
            row = row[mask]
        if row.numel() > 1:
            variances.append(((row - row.mean()) ** 2).mean())
    if not variances:
        raise ValueError("calibration needs at least one state with two legal actions")
    scale = float(torch.stack(variances).mean().sqrt())
    if not math.isfinite(scale):
        raise ValueError("calibration scale is not finite")
    return max(scale, floor)


def distillation_loss(
    logits: Tensor, teacher_target: Tensor, phase_mask: Tensor,
    hard_target: Tensor = None, temperature: float = 2.0,
    ce_weight: float = 0.2, action_only: Tensor = None,
) -> Dict[str, Tensor]:
    """Batch-mean masked T² KL + confidence-gated hard-label CE.

    For rows carrying only action labels/votes, use ordinary (soft) CE at
    T=1 instead. Targets and quality weights never receive gradients.
    Gating avoids making an arbitrary best phase out of near ties; it is not
    a claim that policy entropy is a calibrated measure of teacher quality.
    """
    temperature = _positive(temperature, "temperature")
    if not math.isfinite(ce_weight) or ce_weight < 0:
        raise ValueError("ce_weight must be finite and nonnegative")
    mask = phase_mask.bool()
    target = teacher_target.detach().to(logits)
    if logits.ndim != 2 or logits.shape != target.shape or mask.shape != logits.shape:
        raise ValueError("logits, targets and masks must share [batch, phases]")
    if not mask.any(-1).all() or not torch.isfinite(logits[mask]).all():
        raise ValueError("each sample needs finite logits on at least one legal phase")
    if (not torch.isfinite(target).all() or (target < 0).any()
            or (target[~mask] != 0).any()
            or not torch.allclose(target.sum(-1), torch.ones_like(target[:, 0]), atol=1e-5)):
        raise ValueError("target must be a normalized distribution over legal phases only")
    b = len(logits)
    if b == 0:
        raise ValueError("empty batch")
    actions = torch.zeros(b, device=logits.device, dtype=torch.bool) if action_only is None else action_only.bool()
    if actions.shape != (b,):
        raise ValueError("action_only must have shape [batch]")
    masked_logits = logits.masked_fill(~mask, -torch.inf)
    soft_logp = F.log_softmax(masked_logits / temperature, dim=-1).masked_fill(~mask, 0)
    logp = F.log_softmax(masked_logits, dim=-1).masked_fill(~mask, 0)
    target_log = target.clamp_min(torch.finfo(target.dtype).tiny).log()
    per_kl = (target * (target_log - soft_logp)).sum(-1) * temperature ** 2
    per_action_ce = -(target * logp).sum(-1)
    per_hard_ce = torch.zeros_like(per_kl)
    if hard_target is not None:
        if hard_target.shape != (b,):
            raise ValueError("hard_target must have shape [batch]")
        eligible = (hard_target != -100) & ~actions
        selected = hard_target[eligible]
        if ((selected < 0).any() or (selected >= logits.shape[1]).any()
                or not mask[eligible].gather(1, selected[:, None]).all()):
            raise ValueError("hard targets must be legal actions or -100")
        if eligible.any():
            per_hard_ce[eligible] = -logp[eligible].gather(1, selected[:, None]).squeeze(-1)
    kl = per_kl.masked_fill(actions, 0).mean()
    ce = per_hard_ce.mean()
    action_ce = per_action_ce.masked_fill(~actions, 0).mean()
    return {"loss": kl + ce_weight * ce + action_ce, "kl": kl, "ce": ce,
            "action_ce": action_ce}
