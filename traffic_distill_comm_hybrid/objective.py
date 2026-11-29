"""Strict, graph-balanced objectives for teacher-guided on-policy training.

The actor emits one categorical distribution per controlled junction, but a
training batch can contain networks with very different junction counts.  All
per-node objectives in this module therefore reduce in two stages: mean over
nodes in a graph snapshot, then mean over graph snapshots.  No product of
joint-action probability ratios is formed.

The traffic reward deliberately charges every eligible but unfinished trip at
every decision interval.  This is a finite-horizon total-time-spent objective,
not completed-vehicle-only travel time.  Its normalization constants live in
an immutable configuration and must be fixed before a rollout begins.
"""

from dataclasses import asdict, dataclass
import math
from typing import Dict, Optional, Tuple

import torch
from torch import Tensor
from torch.nn import functional as F


def _finite_number(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(name + " must be a finite number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(name + " must be finite")
    return value


def _positive(value, name: str) -> float:
    value = _finite_number(value, name)
    if value <= 0:
        raise ValueError(name + " must be positive")
    return value


def _nonnegative(value, name: str) -> float:
    value = _finite_number(value, name)
    if value < 0:
        raise ValueError(name + " must be nonnegative")
    return value


def _floating_vector(value: Tensor, name: str) -> Tensor:
    if (not torch.is_tensor(value) or value.ndim != 1
            or value.numel() == 0 or not value.is_floating_point()):
        raise ValueError(name + " must be a nonempty floating vector")
    if not torch.isfinite(value).all():
        raise ValueError(name + " must be finite")
    return value


def _validate_graph_index(graph_index: Tensor, nodes: int, device: torch.device) -> Tensor:
    if (not torch.is_tensor(graph_index) or graph_index.dtype != torch.long
            or graph_index.ndim != 1 or graph_index.shape[0] != nodes
            or graph_index.device != device or nodes == 0
            or (graph_index < 0).any()):
        raise ValueError(
            "graph_index must be a nonempty, nonnegative int64 tensor on the "
            "same device with shape [nodes]"
        )
    return graph_index


def graph_mean(
    per_node: Tensor,
    graph_index: Tensor,
    valid_mask: Optional[Tensor] = None,
) -> Tensor:
    """Mean valid nodes within each graph, then give every represented graph equal weight.

    Graphs without a valid node are omitted.  This is useful for optional
    teacher labels; at least one graph must remain.  PPO/value/entropy callers
    do not pass a validity mask, so every graph is necessarily represented.
    """
    per_node = _floating_vector(per_node, "per_node")
    graph_index = _validate_graph_index(graph_index, len(per_node), per_node.device)
    if valid_mask is None:
        valid = torch.ones_like(graph_index, dtype=torch.bool)
    else:
        if (not torch.is_tensor(valid_mask) or valid_mask.dtype != torch.bool
                or valid_mask.shape != graph_index.shape
                or valid_mask.device != per_node.device):
            raise ValueError("valid_mask must be bool [nodes] on the same device")
        valid = valid_mask
    means = []
    for graph in torch.unique(graph_index, sorted=True):
        selected = (graph_index == graph) & valid
        if selected.any():
            means.append(per_node[selected].mean())
    if not means:
        raise ValueError("graph reduction needs at least one valid node")
    return torch.stack(means).mean()


def _aligned_vectors(reference: Tensor, *named_values: Tuple[str, Tensor]) -> None:
    for name, value in named_values:
        _floating_vector(value, name)
        if (value.shape != reference.shape or value.device != reference.device
                or value.dtype != reference.dtype):
            raise ValueError(name + " must align with the reference node vector")


def ppo_clipped_loss(
    new_log_prob: Tensor,
    old_log_prob: Tensor,
    advantage: Tensor,
    graph_index: Tensor,
    clip_epsilon: float = 0.2,
) -> Dict[str, Tensor]:
    """Per-node PPO clipped surrogate with junction -> graph reduction.

    ``old_log_prob`` and ``advantage`` are rollout data and are detached here.
    Log-probabilities must describe the exact executed local action under the
    behavior and current policies respectively.
    """
    new_log_prob = _floating_vector(new_log_prob, "new_log_prob")
    _aligned_vectors(new_log_prob, ("old_log_prob", old_log_prob), ("advantage", advantage))
    graph_index = _validate_graph_index(graph_index, len(new_log_prob), new_log_prob.device)
    clip_epsilon = _positive(clip_epsilon, "clip_epsilon")
    if clip_epsilon >= 1:
        raise ValueError("clip_epsilon must be smaller than 1")

    old = old_log_prob.detach()
    advantages = advantage.detach()
    log_ratio = new_log_prob - old
    ratio = log_ratio.exp()
    if not torch.isfinite(ratio).all():
        raise ValueError("policy probability ratio is nonfinite")
    unclipped = ratio * advantages
    clipped_ratio = ratio.clamp(1.0 - clip_epsilon, 1.0 + clip_epsilon)
    clipped = clipped_ratio * advantages
    per_node_loss = -torch.minimum(unclipped, clipped)
    policy = graph_mean(per_node_loss, graph_index)

    # This nonnegative sampled approximation is more diagnostic than
    # mean(old_log_prob - new_log_prob), which can be negative on a minibatch.
    approx_kl = graph_mean((ratio - 1.0) - log_ratio, graph_index)
    clip_fraction = graph_mean(
        ((ratio - 1.0).abs() > clip_epsilon).to(new_log_prob.dtype), graph_index
    )
    return {
        "loss": policy,
        "policy_loss": policy,
        "approx_kl": approx_kl,
        "clip_fraction": clip_fraction,
    }


def value_loss(
    values: Tensor,
    returns: Tensor,
    graph_index: Optional[Tensor] = None,
    old_values: Optional[Tensor] = None,
    clip_epsilon: Optional[float] = None,
) -> Dict[str, Tensor]:
    """Half squared-error, optionally with PPO value clipping.

    The hybrid centralized critic emits one value per graph, in which case
    ``graph_index=None`` directly averages that graph vector.  Passing a node
    ``graph_index`` retains the junction-then-graph reduction for alternative
    per-node critics.
    """
    values = _floating_vector(values, "values")
    _aligned_vectors(values, ("returns", returns))
    if graph_index is not None:
        graph_index = _validate_graph_index(graph_index, len(values), values.device)

    def reduce(vector: Tensor) -> Tensor:
        return vector.mean() if graph_index is None else graph_mean(vector, graph_index)

    targets = returns.detach()
    squared = (values - targets).square()
    clip_fraction = values.new_zeros(())
    if (old_values is None) != (clip_epsilon is None):
        raise ValueError("old_values and clip_epsilon must be supplied together")
    if old_values is not None:
        _aligned_vectors(values, ("old_values", old_values))
        epsilon = _positive(clip_epsilon, "clip_epsilon")
        old = old_values.detach()
        clipped_values = old + (values - old).clamp(-epsilon, epsilon)
        clipped_squared = (clipped_values - targets).square()
        use_clipped = clipped_squared > squared
        squared = torch.maximum(squared, clipped_squared)
        clip_fraction = reduce(use_clipped.to(values.dtype))
    loss = 0.5 * reduce(squared)
    return {"loss": loss, "value_loss": loss, "value_clip_fraction": clip_fraction}


def _validate_policy(logits: Tensor, phase_mask: Tensor, graph_index: Tensor) -> Tensor:
    if not torch.is_tensor(logits) or logits.ndim != 2 or not logits.is_floating_point():
        raise ValueError("logits must be a floating tensor [nodes, phases]")
    if (not torch.is_tensor(phase_mask) or phase_mask.dtype != torch.bool
            or phase_mask.shape != logits.shape or phase_mask.device != logits.device):
        raise ValueError("phase_mask must be bool [nodes, phases] on the logits device")
    if logits.shape[0] == 0 or logits.shape[1] == 0 or not phase_mask.any(-1).all():
        raise ValueError("each node needs at least one legal phase")
    if not torch.isfinite(logits[phase_mask]).all():
        raise ValueError("legal phase logits must be finite")
    return _validate_graph_index(graph_index, logits.shape[0], logits.device)


def masked_policy_entropy(logits: Tensor, phase_mask: Tensor, graph_index: Tensor) -> Tensor:
    """Categorical entropy over legal phases with graph-balanced reduction."""
    graph_index = _validate_policy(logits, phase_mask, graph_index)
    masked = logits.masked_fill(~phase_mask, -torch.inf)
    log_prob = F.log_softmax(masked, dim=-1).masked_fill(~phase_mask, 0.0)
    probability = log_prob.exp().masked_fill(~phase_mask, 0.0)
    per_node = -(probability * log_prob).sum(-1)
    return graph_mean(per_node, graph_index)


def action_teacher_ce(
    logits: Tensor,
    teacher_actions: Tensor,
    phase_mask: Tensor,
    graph_index: Tensor,
    teacher_valid: Optional[Tensor] = None,
    label_smoothing: float = 0.0,
) -> Dict[str, Tensor]:
    """Legal-action CE for hard teacher labels with equal graph weighting.

    ``-100`` is the only accepted missing-label sentinel.  If ``teacher_valid``
    is supplied it must agree with that sentinel.  Label smoothing distributes
    mass uniformly over this node's legal actions only.
    """
    graph_index = _validate_policy(logits, phase_mask, graph_index)
    nodes, phases = logits.shape
    if (not torch.is_tensor(teacher_actions) or teacher_actions.dtype != torch.long
            or teacher_actions.shape != (nodes,) or teacher_actions.device != logits.device):
        raise ValueError("teacher_actions must be int64 [nodes] on the logits device")
    if teacher_valid is None:
        valid = teacher_actions != -100
    else:
        if (not torch.is_tensor(teacher_valid) or teacher_valid.dtype != torch.bool
                or teacher_valid.shape != (nodes,) or teacher_valid.device != logits.device):
            raise ValueError("teacher_valid must be bool [nodes] on the logits device")
        valid = teacher_valid
        if ((teacher_actions == -100) != ~valid).any():
            raise ValueError("missing teacher actions must use -100 and match teacher_valid")
    if not valid.any():
        raise ValueError("teacher CE needs at least one valid label")
    selected = teacher_actions[valid]
    if ((selected < 0).any() or (selected >= phases).any()
            or not phase_mask[valid].gather(1, selected[:, None]).all()):
        raise ValueError("every valid teacher action must select a legal phase")
    smoothing = _nonnegative(label_smoothing, "label_smoothing")
    if smoothing >= 1:
        raise ValueError("label_smoothing must be smaller than 1")

    masked = logits.masked_fill(~phase_mask, -torch.inf)
    log_prob = F.log_softmax(masked, dim=-1).masked_fill(~phase_mask, 0.0)
    safe_actions = teacher_actions.clamp_min(0)
    hard_ce = -log_prob.gather(1, safe_actions[:, None]).squeeze(-1)
    legal_count = phase_mask.sum(-1).to(logits.dtype)
    uniform_ce = -log_prob.sum(-1) / legal_count
    per_node = (1.0 - smoothing) * hard_ce + smoothing * uniform_ce
    ce = graph_mean(per_node, graph_index, valid)
    prediction = masked.argmax(-1)
    accuracy = graph_mean((prediction == safe_actions).to(logits.dtype), graph_index, valid)
    return {"loss": ce, "teacher_ce": ce, "teacher_accuracy": accuracy}


def _scalar_tensor(value: Tensor, name: str) -> Tensor:
    if (not torch.is_tensor(value) or value.numel() != 1
            or not value.is_floating_point() or not torch.isfinite(value).all()):
        raise ValueError(name + " must be one finite floating scalar tensor")
    return value.reshape(())


def hybrid_total_loss(
    policy_loss: Tensor,
    value_loss_term: Tensor,
    entropy: Tensor,
    teacher_ce: Tensor,
    *,
    value_coefficient: float = 0.5,
    entropy_coefficient: float = 0.01,
    teacher_coefficient: float = 1.0,
) -> Dict[str, Tensor]:
    """Combine PPO, critic, entropy, and imitation terms without hidden scaling."""
    policy = _scalar_tensor(policy_loss, "policy_loss")
    value = _scalar_tensor(value_loss_term, "value_loss_term")
    entropy = _scalar_tensor(entropy, "entropy")
    teacher = _scalar_tensor(teacher_ce, "teacher_ce")
    tensors = (policy, value, entropy, teacher)
    if any(item.device != policy.device for item in tensors):
        raise ValueError("hybrid loss components must be on one device")
    value_coefficient = _nonnegative(value_coefficient, "value_coefficient")
    entropy_coefficient = _nonnegative(entropy_coefficient, "entropy_coefficient")
    teacher_coefficient = _nonnegative(teacher_coefficient, "teacher_coefficient")
    weighted_value = value_coefficient * value
    weighted_entropy = entropy_coefficient * entropy
    weighted_teacher = teacher_coefficient * teacher
    total = policy + weighted_value - weighted_entropy + weighted_teacher
    return {
        "loss": total,
        "policy_loss": policy,
        "value_loss": value,
        "entropy": entropy,
        "teacher_ce": teacher,
        "weighted_value_loss": weighted_value,
        "weighted_entropy_bonus": weighted_entropy,
        "weighted_teacher_ce": weighted_teacher,
    }


@torch.no_grad()
def generalized_advantage_estimate(
    rewards: Tensor,
    values: Tensor,
    terminated: Tensor,
    truncated: Optional[Tensor] = None,
    next_values: Optional[Tensor] = None,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> Tuple[Tensor, Tensor]:
    """Compute GAE independently for graph trajectories.

    Shapes are ``rewards/terminated/truncated=[time, graphs]`` and
    ``values=[time + 1, graphs]``.  True termination suppresses bootstrap.
    Time-limit truncation keeps the final-observation value bootstrap but stops
    the recursive advantage chain, so it cannot leak into a reset episode.

    For a truncation before the final stored transition, ``values[t + 1]`` is
    the next episode's reset-state value and cannot also represent the previous
    episode's final observation.  Such buffers must supply explicit
    ``next_values=[time, graphs]``; otherwise this function fails instead of
    silently bootstrapping from the wrong state.
    """
    if (not torch.is_tensor(rewards) or rewards.ndim != 2
            or not rewards.is_floating_point() or rewards.numel() == 0
            or not torch.isfinite(rewards).all()):
        raise ValueError("rewards must be a nonempty finite floating [time, graphs] tensor")
    time_steps, graphs = rewards.shape
    if (not torch.is_tensor(values) or not values.is_floating_point()
            or values.shape != (time_steps + 1, graphs)
            or values.device != rewards.device or values.dtype != rewards.dtype
            or not torch.isfinite(values).all()):
        raise ValueError("values must be finite [time + 1, graphs] on the rewards device")
    if (not torch.is_tensor(terminated) or terminated.dtype != torch.bool
            or terminated.shape != rewards.shape or terminated.device != rewards.device):
        raise ValueError("terminated must be bool [time, graphs] on the rewards device")
    if truncated is None:
        truncated = torch.zeros_like(terminated)
    elif (not torch.is_tensor(truncated) or truncated.dtype != torch.bool
          or truncated.shape != rewards.shape or truncated.device != rewards.device):
        raise ValueError("truncated must be bool [time, graphs] on the rewards device")
    if (terminated & truncated).any():
        raise ValueError("a transition cannot be both terminated and truncated")
    if next_values is None:
        if time_steps > 1 and truncated[:-1].any():
            raise ValueError(
                "internal truncation requires per-transition next_values"
            )
        successor_values = values[1:]
    else:
        if (not torch.is_tensor(next_values) or not next_values.is_floating_point()
                or next_values.shape != rewards.shape
                or next_values.device != rewards.device
                or next_values.dtype != rewards.dtype
                or not torch.isfinite(next_values).all()):
            raise ValueError(
                "next_values must be finite [time, graphs] on the rewards device"
            )
        successor_values = next_values
    gamma = _nonnegative(gamma, "gamma")
    gae_lambda = _nonnegative(gae_lambda, "gae_lambda")
    if gamma > 1 or gae_lambda > 1:
        raise ValueError("gamma and gae_lambda must be in [0, 1]")

    advantages = torch.zeros_like(rewards)
    next_advantage = torch.zeros(graphs, dtype=rewards.dtype, device=rewards.device)
    for step in range(time_steps - 1, -1, -1):
        bootstrap = (~terminated[step]).to(rewards.dtype)
        continuation = (~(terminated[step] | truncated[step])).to(rewards.dtype)
        delta = (
            rewards[step]
            + gamma * bootstrap * successor_values[step]
            - values[step]
        )
        next_advantage = delta + gamma * gae_lambda * continuation * next_advantage
        advantages[step] = next_advantage
    return advantages, advantages + values[:-1]


# Short integration-friendly alias.
compute_gae = generalized_advantage_estimate


@dataclass(frozen=True)
class TrafficRewardConfig:
    """Immutable, scenario-fixed scales and weights for traffic outcome reward."""

    eligible_demand_normalizer: float
    queue_normalizer: float
    spillback_normalizer: float
    starvation_normalizer: float
    decision_interval_seconds: float = 10.0
    backlog_weight: float = 1.0
    queue_weight: float = 0.1
    spillback_weight: float = 0.5
    starvation_weight: float = 0.1
    terminal_unfinished_weight: float = 10.0

    def __post_init__(self) -> None:
        for name in (
            "eligible_demand_normalizer", "queue_normalizer",
            "spillback_normalizer", "starvation_normalizer",
            "decision_interval_seconds",
        ):
            object.__setattr__(self, name, _positive(getattr(self, name), name))
        for name in (
            "backlog_weight", "queue_weight", "spillback_weight",
            "starvation_weight", "terminal_unfinished_weight",
        ):
            object.__setattr__(self, name, _nonnegative(getattr(self, name), name))


@dataclass(frozen=True)
class TrafficRewardBreakdown:
    reward: float
    total_cost: float
    backlog: int
    normalized_backlog: float
    normalized_queue: float
    normalized_spillback: float
    normalized_starvation: float
    backlog_cost: float
    queue_cost: float
    spillback_cost: float
    starvation_cost: float
    terminal_unfinished_cost: float
    terminal: bool

    def as_dict(self) -> Dict[str, object]:
        """Return a JSON-serializable copy for rollout diagnostics."""
        return asdict(self)


def _count(value, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(name + " must be a nonnegative integer")
    numeric = _finite_number(value, name)
    if numeric < 0 or not numeric.is_integer():
        raise ValueError(name + " must be a nonnegative integer")
    return int(numeric)


def traffic_outcome_reward(
    config: TrafficRewardConfig,
    *,
    eligible: int,
    completed: int,
    queue: float,
    spillback: float,
    starvation: float,
    terminal: bool = False,
) -> TrafficRewardBreakdown:
    """Pure reward calculation from simulator-independent outcome counts.

    ``eligible`` is demand scheduled by the current tick.  ``completed`` must
    mean vehicles that genuinely left the simulator; lane-link disappearance
    or completed-trip-only travel time is not an acceptable substitute.
    """
    if not isinstance(config, TrafficRewardConfig):
        raise TypeError("config must be TrafficRewardConfig")
    eligible = _count(eligible, "eligible")
    completed = _count(completed, "completed")
    if completed > eligible:
        raise ValueError("completed cannot exceed eligible demand")
    queue = _nonnegative(queue, "queue")
    spillback = _nonnegative(spillback, "spillback")
    starvation = _nonnegative(starvation, "starvation")
    if not isinstance(terminal, bool):
        raise ValueError("terminal must be bool")

    backlog = eligible - completed
    normalized_backlog = backlog / config.eligible_demand_normalizer
    normalized_queue = queue / config.queue_normalizer
    normalized_spillback = spillback / config.spillback_normalizer
    normalized_starvation = starvation / config.starvation_normalizer
    seconds = config.decision_interval_seconds
    backlog_cost = seconds * config.backlog_weight * normalized_backlog
    queue_cost = seconds * config.queue_weight * normalized_queue
    spillback_cost = seconds * config.spillback_weight * normalized_spillback
    starvation_cost = seconds * config.starvation_weight * normalized_starvation
    terminal_cost = (
        config.terminal_unfinished_weight * normalized_backlog if terminal else 0.0
    )
    total_cost = backlog_cost + queue_cost + spillback_cost + starvation_cost + terminal_cost
    if not math.isfinite(total_cost):
        raise ValueError("traffic reward cost is nonfinite")
    return TrafficRewardBreakdown(
        reward=-total_cost,
        total_cost=total_cost,
        backlog=backlog,
        normalized_backlog=normalized_backlog,
        normalized_queue=normalized_queue,
        normalized_spillback=normalized_spillback,
        normalized_starvation=normalized_starvation,
        backlog_cost=backlog_cost,
        queue_cost=queue_cost,
        spillback_cost=spillback_cost,
        starvation_cost=starvation_cost,
        terminal_unfinished_cost=terminal_cost,
        terminal=terminal,
    )


class TrafficOutcomeReward:
    """Stateful validator/accumulator around :func:`traffic_outcome_reward`."""

    def __init__(self, config: TrafficRewardConfig):
        if not isinstance(config, TrafficRewardConfig):
            raise TypeError("config must be TrafficRewardConfig")
        self.config = config
        self.reset()

    def reset(self) -> None:
        self.steps = 0
        self.total_reward = 0.0
        self.total_cost = 0.0
        self.total_backlog_cost = 0.0
        self.total_queue_cost = 0.0
        self.total_spillback_cost = 0.0
        self.total_starvation_cost = 0.0
        self.total_terminal_unfinished_cost = 0.0
        self.last_eligible = 0
        self.last_completed = 0
        self.last_backlog = 0
        self.terminal_seen = False

    def step(
        self,
        *,
        eligible: int,
        completed: int,
        queue: float,
        spillback: float,
        starvation: float,
        terminal: bool = False,
    ) -> TrafficRewardBreakdown:
        if self.terminal_seen:
            raise RuntimeError("reward tracker must be reset after a terminal step")
        eligible = _count(eligible, "eligible")
        completed = _count(completed, "completed")
        result = traffic_outcome_reward(
            self.config,
            eligible=eligible,
            completed=completed,
            queue=queue,
            spillback=spillback,
            starvation=starvation,
            terminal=terminal,
        )
        if eligible < self.last_eligible:
            raise ValueError("eligible demand cannot decrease within an episode")
        if completed < self.last_completed:
            raise ValueError("completed trips cannot decrease within an episode")
        self.steps += 1
        self.total_reward += result.reward
        self.total_cost += result.total_cost
        self.total_backlog_cost += result.backlog_cost
        self.total_queue_cost += result.queue_cost
        self.total_spillback_cost += result.spillback_cost
        self.total_starvation_cost += result.starvation_cost
        self.total_terminal_unfinished_cost += result.terminal_unfinished_cost
        self.last_eligible = eligible
        self.last_completed = completed
        self.last_backlog = result.backlog
        self.terminal_seen = terminal
        return result

    def summary(self) -> Dict[str, object]:
        return {
            "steps": self.steps,
            "total_reward": self.total_reward,
            "total_cost": self.total_cost,
            "backlog_cost": self.total_backlog_cost,
            "queue_cost": self.total_queue_cost,
            "spillback_cost": self.total_spillback_cost,
            "starvation_cost": self.total_starvation_cost,
            "terminal_unfinished_cost": self.total_terminal_unfinished_cost,
            "last_eligible": self.last_eligible,
            "last_completed": self.last_completed,
            "last_backlog": self.last_backlog,
            "terminal_seen": self.terminal_seen,
            "config": asdict(self.config),
        }
