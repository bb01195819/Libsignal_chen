"""Fine-tune a V4 communication actor with CityFlow PPO and teacher guidance.

This is an on-policy trainer: the student, never the DQN teacher, controls every
recorded rollout action.  Frozen DQNs are queried on those same states only for
an annealed auxiliary cross-entropy term.  Static V4 JSONL demonstrations are
not treated as PPO transitions.

The saved ``best_training_return.pt`` is the behavior policy that actually
generated the best training rollout, not the policy produced by updating on
that rollout.  It remains a diagnostic candidate rather than a final
model-selection result.  Rerank candidates on disjoint closed-loop validation
flows/seeds before evaluating an untouched final test.
"""

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import gc
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np
import torch

from traffic_distill.dqn_smoke import (
    build_world,
    greedy_actions as dqn_greedy_actions,
    load_teachers,
    sha256,
)
from traffic_distill.train import _write_json
from traffic_distill_comm.cityflow import CommunicationAdapter
from traffic_distill_comm.data import collate_graphs
from traffic_distill_comm_stable.train import _atomic_torch_save
from traffic_distill_comm_stable.training_utils import optimizer_parameter_groups

from . import FEATURE_SCHEMA, MODEL_VARIANT, PARENT_MODEL_VARIANT
from .model import CommunicationActorCritic
from .objective import (
    TrafficOutcomeReward,
    TrafficRewardConfig,
    action_teacher_ce,
    generalized_advantage_estimate,
    hybrid_total_loss,
    masked_policy_entropy,
    ppo_clipped_loss,
    value_loss,
)


@dataclass
class Transition:
    snapshot: Any
    actions: torch.Tensor
    old_log_probs: torch.Tensor
    old_value: float
    reward: float
    teacher_actions: torch.Tensor
    teacher_valid: torch.Tensor
    policy_version: int
    network_id: str
    advantage: float = 0.0
    return_value: float = 0.0


@dataclass
class ScenarioContext:
    spec: Mapping[str, Any]
    runtime_config: Mapping[str, Any]
    world: Any
    teachers: Sequence[Any]
    teacher_provenance: Sequence[Mapping[str, Any]]
    adapter: CommunicationAdapter
    flow_id: str
    reward: TrafficOutcomeReward
    incoming_lanes: Sequence[str]
    incoming_storage: Mapping[str, float]


@dataclass(frozen=True)
class SnapshotReference:
    """Byte-range reference to one JSON graph in an on-disk rollout shard."""

    path: str
    offset: int
    length: int

    def load(self) -> Mapping[str, Any]:
        with Path(self.path).open("rb") as source:
            source.seek(self.offset)
            payload = source.read(self.length)
        if len(payload) != self.length:
            raise RuntimeError("rollout snapshot shard was truncated")
        record = json.loads(payload.decode("utf-8"))
        if not isinstance(record, Mapping):
            raise ValueError("rollout snapshot must decode to a graph object")
        return record


class RolloutSnapshotWriter:
    """Append large graph observations to disk instead of retaining Python trees."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.stream = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("xb")
        return self

    def write(self, snapshot: Mapping[str, Any]) -> SnapshotReference:
        if self.stream is None:
            raise RuntimeError("rollout writer is not open")
        payload = json.dumps(
            snapshot, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode("utf-8")
        offset = self.stream.tell()
        self.stream.write(payload + b"\n")
        return SnapshotReference(str(self.path.resolve()), offset, len(payload))

    def __exit__(self, exc_type, exc, traceback):
        if self.stream is not None:
            self.stream.flush()
            self.stream.close()
            self.stream = None
        return False


def _load_snapshot(value: Any) -> Mapping[str, Any]:
    if isinstance(value, SnapshotReference):
        return value.load()
    if not isinstance(value, Mapping):
        raise ValueError("transition snapshot must be a graph mapping or reference")
    return value


def _to_device(batch: Mapping[str, Any], device: torch.device) -> Dict[str, Any]:
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


@contextmanager
def _preserve_policy_rng():
    """Keep environment/teacher construction from perturbing actor sampling."""

    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_states = (
        torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    )
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def _scheduled_demand(flow_specs, terminal_time: float, simulator_interval: float) -> int:
    """Mirror World eligibility at a fixed future time without moving CityFlow."""

    if not math.isfinite(terminal_time) or terminal_time <= 0:
        raise ValueError("terminal_time must be finite and positive")
    if not math.isfinite(simulator_interval) or simulator_interval <= 0:
        raise ValueError("simulator_interval must be finite and positive")
    eligible = 0
    last_tick = terminal_time - simulator_interval
    for flow in flow_specs:
        start = float(flow.get("startTime", 0))
        end = float(flow.get("endTime", -1))
        interval = float(flow.get("interval", 1))
        if interval <= 0:
            continue
        final = last_tick if end < 0 else min(last_tick, end)
        if final < start:
            continue
        eligible += int(math.floor((final - start + 1e-9) / interval)) + 1
    if eligible < 1:
        raise ValueError("training horizon contains no scheduled demand")
    return eligible


def _latest_scheduled_departure(flow_specs) -> float:
    """Return an upper bound on the final departure time in a flow file."""

    latest = -float("inf")
    for flow in flow_specs:
        interval = float(flow.get("interval", 1))
        if interval <= 0:
            continue
        start = float(flow.get("startTime", 0))
        end = float(flow.get("endTime", -1))
        if not math.isfinite(start) or not math.isfinite(end):
            raise ValueError("flow departure times must be finite")
        # An open-ended repeated flow has no finite full-demand horizon.
        if end < 0:
            return float("inf")
        latest = max(latest, start, end)
    if latest == -float("inf"):
        raise ValueError("scenario has no valid scheduled flow")
    return latest


def _incoming_lane_geometry(adapter: CommunicationAdapter):
    incoming = sorted({
        movement[0]
        for iid in adapter.intersection_ids
        for movement in adapter.layouts[iid]["movements"]
    })
    if not incoming:
        raise ValueError("scenario has no controlled incoming lanes")
    storage = {
        lane: max(float(adapter.lanes[lane]["length"]) / 7.5, 1.0)
        for lane in incoming
    }
    return incoming, storage


def _traffic_measurements(context: ScenarioContext, spillback_threshold: float):
    world = context.world
    counts = world.eng.get_lane_vehicle_count()
    queues = world.eng.get_lane_waiting_vehicle_count()
    queue = 0.0
    spillback = 0.0
    for lane in context.incoming_lanes:
        if lane not in counts or lane not in queues:
            raise ValueError("CityFlow omitted controlled lane measurements: " + lane)
        count, waiting = float(counts[lane]), float(queues[lane])
        if not (math.isfinite(count) and math.isfinite(waiting) and 0 <= waiting <= count):
            raise ValueError("lane counts must be finite with total >= waiting >= 0")
        queue += waiting
        storage = context.incoming_storage[lane]
        occupancy = min(1.0, count * 5.0 / float(context.adapter.lanes[lane]["length"]))
        queue_ratio = waiting / storage
        spillback += float(max(occupancy, queue_ratio) >= spillback_threshold)
    completed, eligible, _ = world.get_completion_stats()
    return {
        "eligible": int(eligible),
        "completed": int(completed),
        "queue": queue,
        "spillback": spillback,
        # Max-red/starvation requires an explicit action shield/state tracker.
        # Keep it zero rather than inventing a proxy from phase IDs.
        "starvation": 0.0,
    }


def _teacher_actions(snapshot, teachers_by_id):
    proposed = dqn_greedy_actions(list(teachers_by_id.values()))
    actions, valid = [], []
    for node in snapshot["nodes"]:
        iid = node["intersection_id"]
        action = int(proposed[iid])
        legal = 0 <= action < len(node["phase_mask"]) and bool(node["phase_mask"][action])
        actions.append(action if legal else -100)
        valid.append(legal)
    return torch.tensor(actions, dtype=torch.long), torch.tensor(valid, dtype=torch.bool)


def _anneal(start: float, end: float, index: int, count: int) -> float:
    # A one-update smoke run should still exercise the protective warm-start
    # coefficient rather than jumping directly to the final weak regularizer.
    fraction = 0.0 if count <= 1 else index / float(count - 1)
    return start + (end - start) * fraction


def _optimizer_groups(model, actor_learning_rate, critic_learning_rate, weight_decay):
    groups = []
    for module, learning_rate in (
        (model.actor, actor_learning_rate),
        (model.value_head, critic_learning_rate),
    ):
        for group in optimizer_parameter_groups(module, weight_decay):
            group["lr"] = learning_rate
            groups.append(group)
    return groups


def _build_context(spec, output, *, tag, seed, warmup, rollout_decisions,
                   action_interval, reward_args,
                   allow_partial_demand_horizon=False) -> ScenarioContext:
    # Classic DQN constructors randomly initialize modules before loading the
    # checkpoint.  Restore every process RNG afterward so network order and
    # teacher count cannot change the student's Categorical action stream.
    with _preserve_policy_rng():
        world, config = build_world(spec, output, tag, seed)
        teachers, provenance = load_teachers(world, spec)
    # Teachers subscribe observation functions during construction.  Reset only
    # after they exist, matching the audited teacher-collection path.
    world.reset()
    adapter = CommunicationAdapter(
        world, history_length=4,
        action_interval_seconds=action_interval * world.interval,
    )
    incoming, storage = _incoming_lane_geometry(adapter)
    decision_interval_seconds = action_interval * world.interval
    clearance_seconds = max(
        float(intersection.yellow_phase_time)
        for intersection in world.intersections
    )
    # A high-level PPO action must have reached its requested green phase by
    # the next decision boundary.  Equality is insufficient in the current
    # CityFlow wrapper: the switch out of yellow occurs on the following tick.
    if decision_interval_seconds <= clearance_seconds:
        raise ValueError(
            "action interval {:.3f}s must exceed the largest {:.3f}s "
            "yellow/clearance time".format(
                decision_interval_seconds, clearance_seconds
            )
        )
    horizon = (warmup + rollout_decisions * action_interval) * world.interval
    last_simulated_tick = horizon - world.interval
    latest_departure = _latest_scheduled_departure(world.flow_specs)
    if (
        not allow_partial_demand_horizon
        and latest_departure > last_simulated_tick + 1e-9
    ):
        raise ValueError(
            "training horizon {:.3f}s excludes scheduled demand through "
            "{:.3f}s; use a full episode or explicitly pass "
            "--allow-partial-demand-horizon for a plumbing smoke test".format(
                horizon, latest_departure
            )
        )
    demand = _scheduled_demand(world.flow_specs, horizon, world.interval)
    queue_normalizer = sum(storage.values())
    reward_config = TrafficRewardConfig(
        eligible_demand_normalizer=float(demand),
        queue_normalizer=float(queue_normalizer),
        spillback_normalizer=float(len(incoming)),
        starvation_normalizer=float(len(adapter.intersection_ids)),
        decision_interval_seconds=float(decision_interval_seconds),
        backlog_weight=reward_args["backlog_weight"],
        queue_weight=reward_args["queue_weight"],
        spillback_weight=reward_args["spillback_weight"],
        starvation_weight=reward_args["starvation_weight"],
        terminal_unfinished_weight=reward_args["terminal_unfinished_weight"],
    )
    return ScenarioContext(
        spec=spec, runtime_config=config, world=world, teachers=teachers,
        teacher_provenance=provenance, adapter=adapter,
        flow_id=Path(config["flowFile"]).stem,
        reward=TrafficOutcomeReward(reward_config),
        incoming_lanes=incoming, incoming_storage=storage,
    )


def _assert_requested_phases_active(world, action_by_id) -> None:
    """Fail if a PPO action has not become the active green by its boundary."""

    mismatches = []
    for iid, requested in action_by_id.items():
        intersection = world.id2intersection[iid]
        in_clearance = intersection._current_phase in intersection.yellow_phase_id
        if in_clearance or intersection.current_phase != requested:
            mismatches.append(
                {
                    "intersection_id": iid,
                    "requested": int(requested),
                    "current_phase": int(intersection.current_phase),
                    "in_clearance": bool(in_clearance),
                }
            )
    if mismatches:
        raise RuntimeError(
            "sampled PPO action was not active at the next decision boundary: "
            + repr(mismatches[:5])
        )


def _collect_rollout(model, context, *, device, policy_version, warmup,
                     rollout_decisions, action_interval, spillback_threshold,
                     network_seed, gamma, gae_lambda, snapshot_writer=None):
    world = context.world
    world.reset()
    context.adapter.reset()
    context.reward.reset()
    teachers_by_id = {teacher.id: teacher for teacher in context.teachers}
    if set(teachers_by_id) != set(context.adapter.intersection_ids):
        raise RuntimeError("teacher and communication intersection IDs disagree")
    if warmup % action_interval:
        raise ValueError("warmup must be divisible by action_interval")
    for _ in range(warmup // action_interval):
        actions = dqn_greedy_actions(context.teachers)
        for _ in range(action_interval):
            world.step([actions[iid] for iid in world.intersection_ids])
        _assert_requested_phases_active(world, actions)

    transitions: List[Transition] = []
    reward_rows = []
    for decision in range(rollout_decisions):
        snapshot = context.adapter.observe_network(decision)
        snapshot.update(
            network_id=context.spec["network_id"],
            flow_id=context.flow_id,
            episode_id="hybrid_update{}_seed{}".format(policy_version, network_seed),
            step=decision,
        )
        teacher_action, teacher_valid = _teacher_actions(snapshot, teachers_by_id)
        batch = _to_device(
            collate_graphs([snapshot], require_targets=False), device
        )
        with torch.no_grad():
            selected = model.sample_actions(batch)
        actions = selected["actions"].detach().cpu()
        old_log_probs = selected["log_probs"].detach().cpu()
        value = float(selected["values"].detach().cpu().item())
        action_by_id = {
            node["intersection_id"]: int(action)
            for node, action in zip(snapshot["nodes"], actions.tolist())
        }
        for _ in range(action_interval):
            world.step([action_by_id[iid] for iid in world.intersection_ids])
        _assert_requested_phases_active(world, action_by_id)
        measurements = _traffic_measurements(context, spillback_threshold)
        terminal = decision + 1 == rollout_decisions
        reward_row = context.reward.step(**measurements, terminal=terminal)
        reward_rows.append(reward_row.as_dict())
        stored_snapshot = snapshot if snapshot_writer is None else snapshot_writer.write(snapshot)
        transitions.append(Transition(
            snapshot=stored_snapshot,
            actions=actions,
            old_log_probs=old_log_probs,
            old_value=value,
            reward=float(reward_row.reward),
            teacher_actions=teacher_action,
            teacher_valid=teacher_valid,
            policy_version=policy_version,
            network_id=context.spec["network_id"],
        ))

    rewards = torch.tensor([row.reward for row in transitions], dtype=torch.float32)[:, None]
    values = torch.tensor(
        [row.old_value for row in transitions] + [0.0], dtype=torch.float32
    )[:, None]
    terminated = torch.zeros_like(rewards, dtype=torch.bool)
    terminated[-1] = True  # the configured finite-horizon objective ends here
    advantages, returns = generalized_advantage_estimate(
        rewards, values, terminated, gamma=gamma, gae_lambda=gae_lambda
    )
    for transition, advantage, target in zip(
        transitions, advantages[:, 0].tolist(), returns[:, 0].tolist()
    ):
        transition.advantage = float(advantage)
        transition.return_value = float(target)
    completed, eligible, completion_rate = world.get_completion_stats()
    summary = {
        "network_id": context.spec["network_id"],
        "flow_id": context.flow_id,
        "policy_version": policy_version,
        "simulator_seed": network_seed,
        "return": sum(row.reward for row in transitions),
        "completed_vehicles": completed,
        "eligible_demand_vehicles": eligible,
        "completion_rate": completion_rate,
        "active_or_waiting_vehicles_at_end": len(world.eng.get_vehicles(include_waiting=True)),
        "completed_only_travel_time_seconds": float(world.get_average_travel_time()),
        "reward": context.reward.summary(),
        "last_reward_breakdown": reward_rows[-1],
    }
    return transitions, summary


def _optimization_batches(transitions, batch_size, rng):
    indices = list(range(len(transitions)))
    rng.shuffle(indices)
    for start in range(0, len(indices), batch_size):
        yield [transitions[index] for index in indices[start:start + batch_size]]


def _update_model(model, optimizer, transitions, *, device, ppo_epochs,
                  batch_size, clip_epsilon, value_coefficient,
                  entropy_coefficient, teacher_coefficient,
                  teacher_label_smoothing, actor_max_grad_norm,
                  critic_max_grad_norm, value_clip_epsilon, seed):
    if not transitions:
        raise ValueError("cannot optimize an empty rollout")
    versions = {row.policy_version for row in transitions}
    if len(versions) != 1:
        raise ValueError("one PPO update cannot mix policy versions")
    raw_advantages = torch.tensor([row.advantage for row in transitions])
    mean, std = raw_advantages.mean(), raw_advantages.std(unbiased=False)
    normalized = (raw_advantages - mean) / std.clamp_min(1e-8)
    for row, advantage in zip(transitions, normalized.tolist()):
        row.advantage = float(advantage)

    rng = random.Random(seed)
    totals: Dict[str, float] = {}
    batches = 0
    model.eval()  # dropout must remain disabled when PPO log-probs are recomputed
    for _ in range(ppo_epochs):
        for rows in _optimization_batches(transitions, batch_size, rng):
            batch = _to_device(
                collate_graphs([_load_snapshot(row.snapshot) for row in rows], require_targets=False),
                device,
            )
            actions = torch.cat([row.actions for row in rows]).to(device)
            old_log_probs = torch.cat([row.old_log_probs for row in rows]).to(device)
            teacher_actions = torch.cat([row.teacher_actions for row in rows]).to(device)
            teacher_valid = torch.cat([row.teacher_valid for row in rows]).to(device)
            graph_advantages = torch.tensor(
                [row.advantage for row in rows], device=device, dtype=torch.float32
            )
            node_advantages = graph_advantages[batch["graph_index"]]
            old_values = torch.tensor(
                [row.old_value for row in rows], device=device, dtype=torch.float32
            )
            returns = torch.tensor(
                [row.return_value for row in rows], device=device, dtype=torch.float32
            )

            evaluated = model.evaluate_actions(batch, actions)
            policy = ppo_clipped_loss(
                evaluated["log_probs"], old_log_probs, node_advantages,
                batch["graph_index"], clip_epsilon=clip_epsilon,
            )
            value_arguments = {}
            if value_clip_epsilon is not None:
                value_arguments = {
                    "old_values": old_values,
                    "clip_epsilon": value_clip_epsilon,
                }
            value = value_loss(
                evaluated["values"], returns, graph_index=None,
                **value_arguments,
            )
            entropy = masked_policy_entropy(
                evaluated["logits"], batch["phase_mask"], batch["graph_index"]
            )
            teacher = action_teacher_ce(
                evaluated["logits"], teacher_actions, batch["phase_mask"],
                batch["graph_index"], teacher_valid=teacher_valid,
                label_smoothing=teacher_label_smoothing,
            )
            combined = hybrid_total_loss(
                policy["loss"], value["loss"], entropy, teacher["loss"],
                value_coefficient=value_coefficient,
                entropy_coefficient=entropy_coefficient,
                teacher_coefficient=teacher_coefficient,
            )
            target_variance = returns.var(unbiased=False)
            if float(target_variance.detach().cpu()) > 1e-12:
                explained_variance = 1.0 - (
                    returns - evaluated["values"]
                ).var(unbiased=False) / target_variance
            else:
                # Defined as zero for constant-target minibatches so JSON
                # monitoring never contains NaN/Inf.
                explained_variance = returns.new_zeros(())
            optimizer.zero_grad(set_to_none=True)
            combined["loss"].backward()
            actor_grad_norm = torch.nn.utils.clip_grad_norm_(
                model.actor.parameters(), actor_max_grad_norm
            )
            critic_grad_norm = torch.nn.utils.clip_grad_norm_(
                model.value_head.parameters(), critic_max_grad_norm
            )
            if not torch.isfinite(actor_grad_norm):
                raise RuntimeError("nonfinite actor gradient norm")
            if not torch.isfinite(critic_grad_norm):
                raise RuntimeError("nonfinite critic gradient norm")
            optimizer.step()
            metrics = {
                "loss": combined["loss"],
                "policy_loss": policy["policy_loss"],
                "value_loss": value["value_loss"],
                "entropy": entropy,
                "teacher_ce": teacher["teacher_ce"],
                "teacher_accuracy": teacher["teacher_accuracy"],
                "approx_kl": policy["approx_kl"],
                "clip_fraction": policy["clip_fraction"],
                "value_clip_fraction": value["value_clip_fraction"],
                "return_mean": returns.mean(),
                "value_mean": evaluated["values"].mean(),
                "explained_variance": explained_variance,
                "actor_grad_norm": actor_grad_norm,
                "critic_grad_norm": critic_grad_norm,
            }
            for key, value_item in metrics.items():
                totals[key] = totals.get(key, 0.0) + float(value_item.detach().cpu())
            batches += 1
    return {key: value / batches for key, value in totals.items()}


def _checkpoint(model, optimizer, *, update, policy_version, checkpoint_role,
                global_decisions, args,
                source_checkpoint, source_sha256, histories, reward_configs,
                scenario_source_sha256):
    return {
        "model_variant": MODEL_VARIANT,
        "parent_model_variant": PARENT_MODEL_VARIANT,
        "feature_schema": FEATURE_SCHEMA,
        "actor_model_config": asdict(model.actor.config),
        "value_hidden_dim": model.value_head.hidden_dim,
        "critic_backprop_to_actor": model.critic_backprop_to_actor,
        "actor_state_dict": {
            key: value.detach().cpu().clone()
            for key, value in model.actor.state_dict().items()
        },
        "critic_state_dict": {
            key: value.detach().cpu().clone()
            for key, value in model.value_head.state_dict().items()
        },
        "optimizer_state_dict": optimizer.state_dict(),
        "update": update,
        "policy_version": policy_version,
        "checkpoint_role": checkpoint_role,
        "global_decisions": global_decisions,
        "source_v4_checkpoint": str(source_checkpoint),
        "source_v4_checkpoint_sha256": source_sha256,
        "source_v4_actor_provenance": model.loaded_actor_provenance,
        "training_arguments": vars(args),
        "reward_configs": reward_configs,
        "scenario_source_sha256": scenario_source_sha256,
        "history": histories,
        "rng_state": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
        "deployment": "actor_state_dict only; critic and DQN teachers are training-only",
        "selection_warning": "training return is not held-out closed-loop validation",
    }


def _scenario_source_hashes(spec: Mapping[str, Any]) -> Dict[str, str]:
    """Hash the effective immutable simulator/teacher inputs without a World."""

    sim_config = Path(spec["sim_config"])
    config = json.loads(sim_config.read_text(encoding="utf-8"))
    data_dir = Path(config["dir"]).resolve()
    flow_file = spec.get("flow_file", config["flowFile"])
    result = {
        "sim_config": sha256(sim_config),
        "model_config": sha256(spec["model_config"]),
        "roadnet": sha256(data_dir / config["roadnetFile"]),
        "flow": sha256(data_dir / flow_file),
    }
    for rank in range(int(spec["expected_intersections"])):
        path = Path(spec["model_directory"]) / "{}_{}.pt".format(
            spec["checkpoint_episode"], rank
        )
        result["teacher_rank_{}".format(rank)] = sha256(path)
    return result


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor-checkpoint", required=True, help="V4 EMA best/candidate checkpoint")
    parser.add_argument("--manifest", default="traffic_distill/dqn_smoke_manifest.json")
    parser.add_argument("--networks", nargs="+", help="network IDs; default all manifest entries")
    parser.add_argument("--output", required=True)
    parser.add_argument("--updates", type=int, default=20)
    parser.add_argument(
        "--rollout-decisions", type=int, default=360,
        help=(
            "decisions in one finite training episode; with the default "
            "10-tick action interval this matches the 3600-tick evaluator"
        ),
    )
    parser.add_argument("--warmup", type=int, default=0, help="teacher-controlled simulator ticks before rollout")
    parser.add_argument("--action-interval", type=int, default=10)
    seed_group = parser.add_mutually_exclusive_group()
    seed_group.add_argument("--train-seed", type=int)
    seed_group.add_argument(
        "--train-seeds", type=int, nargs="+",
        help="collect every listed simulator seed under the same policy version",
    )
    parser.add_argument("--seed", type=int, default=0, help="optimizer/action sampling seed")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4, help="whole graph transitions")
    parser.add_argument("--actor-learning-rate", type=float, default=3e-5)
    parser.add_argument("--critic-learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--clip-epsilon", type=float, default=0.2)
    parser.add_argument(
        "--value-clip-epsilon", type=float,
        help=(
            "independent absolute-unit critic clip; disabled by default "
            "because traffic returns are not on the actor ratio scale"
        ),
    )
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--value-coefficient", type=float, default=0.5)
    parser.add_argument("--entropy-coefficient", type=float, default=0.01)
    parser.add_argument("--teacher-coefficient-start", type=float, default=0.5)
    parser.add_argument("--teacher-coefficient-end", type=float, default=0.05)
    parser.add_argument("--teacher-label-smoothing", type=float, default=0.05)
    parser.add_argument(
        "--max-grad-norm", type=float, default=0.5,
        help="actor gradient norm limit",
    )
    parser.add_argument("--critic-max-grad-norm", type=float, default=1.0)
    parser.add_argument("--backlog-weight", type=float, default=1.0)
    parser.add_argument("--queue-weight", type=float, default=0.1)
    parser.add_argument("--spillback-weight", type=float, default=0.5)
    parser.add_argument("--starvation-weight", type=float, default=0.0,
                        help="reserved; current trainer has no audited max-red tracker")
    parser.add_argument("--terminal-unfinished-weight", type=float, default=10.0)
    parser.add_argument("--spillback-threshold", type=float, default=0.9)
    parser.add_argument("--value-hidden-dim", type=int)
    parser.add_argument(
        "--allow-partial-demand-horizon", action="store_true",
        help="allow a shortened finite-horizon objective for plumbing tests only",
    )
    parser.add_argument(
        "--keep-rollout-snapshots", action="store_true",
        help="retain large per-update graph JSONL shards after a successful update",
    )
    return parser


def _validate_args(args):
    for name in ("updates", "rollout_decisions", "action_interval", "threads",
                 "ppo_epochs", "batch_size"):
        if getattr(args, name) < 1:
            raise ValueError(name + " must be positive")
    if args.warmup < 0 or args.warmup % args.action_interval:
        raise ValueError("warmup must be nonnegative and divisible by action_interval")
    finite_nonnegative = (
        "actor_learning_rate", "critic_learning_rate", "weight_decay",
        "value_coefficient", "entropy_coefficient", "teacher_coefficient_start",
        "teacher_coefficient_end", "teacher_label_smoothing", "backlog_weight",
        "queue_weight", "spillback_weight", "starvation_weight",
        "terminal_unfinished_weight",
    )
    for name in finite_nonnegative:
        value = float(getattr(args, name))
        if not math.isfinite(value) or value < 0:
            raise ValueError(name + " must be finite and nonnegative")
    if args.actor_learning_rate == 0 or args.critic_learning_rate == 0:
        raise ValueError("learning rates must be positive")
    if not 0 < args.clip_epsilon < 1:
        raise ValueError("clip_epsilon must be in (0,1)")
    if not 0 <= args.gamma <= 1 or not 0 <= args.gae_lambda <= 1:
        raise ValueError("gamma and gae_lambda must be in [0,1]")
    if not 0 <= args.teacher_label_smoothing < 1:
        raise ValueError("teacher_label_smoothing must be in [0,1)")
    if args.starvation_weight != 0:
        raise ValueError(
            "starvation_weight must remain zero until an audited max-red "
            "tracker is implemented"
        )
    for name in ("max_grad_norm", "critic_max_grad_norm"):
        value = float(getattr(args, name))
        if not 0 < value or not math.isfinite(value):
            raise ValueError(name + " must be finite and positive")
    if args.value_clip_epsilon is not None:
        if (
            not math.isfinite(args.value_clip_epsilon)
            or args.value_clip_epsilon <= 0
        ):
            raise ValueError("value_clip_epsilon must be finite and positive")
    if not 0 < args.spillback_threshold <= 1:
        raise ValueError("spillback_threshold must be in (0,1]")
    train_seeds = (
        args.train_seeds
        if args.train_seeds is not None
        else [0 if args.train_seed is None else args.train_seed]
    )
    if len(train_seeds) != len(set(train_seeds)):
        raise ValueError("training simulator seeds must not contain duplicates")
    return train_seeds


def main(argv=None):
    args = build_parser().parse_args(argv)
    train_seeds = _validate_args(args)
    output = Path(args.output).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("refusing to overwrite nonempty output: " + str(output))
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(args.actor_checkpoint).resolve()
    manifest = Path(args.manifest).resolve()
    if not checkpoint.is_file() or not manifest.is_file():
        raise FileNotFoundError("actor checkpoint and manifest must exist")
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    specs = payload.get("networks")
    if not isinstance(specs, list) or not specs:
        raise ValueError("manifest needs a nonempty networks list")
    requested = [spec["network_id"] for spec in specs] if args.networks is None else args.networks
    if len(requested) != len(set(requested)):
        raise ValueError("--networks must not contain duplicates")
    by_name = {spec["network_id"]: spec for spec in specs}
    if set(requested) - set(by_name):
        raise ValueError("unknown network IDs: " + str(sorted(set(requested) - set(by_name))))
    specs = [by_name[name] for name in requested]

    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    model = CommunicationActorCritic.from_v4_checkpoint(
        checkpoint, device=str(device), value_hidden_dim=args.value_hidden_dim
    )
    optimizer = torch.optim.AdamW(_optimizer_groups(
        model, args.actor_learning_rate, args.critic_learning_rate, args.weight_decay
    ))
    reward_args = {
        key: getattr(args, key) for key in (
            "backlog_weight", "queue_weight", "spillback_weight",
            "starvation_weight", "terminal_unfinished_weight",
        )
    }
    # Worlds and hundreds of local DQN teachers can be large.  Hash everything
    # up front, but construct exactly one scenario at a time during collection.
    # All scenarios are collected before the optimizer changes the policy, so
    # every transition in one PPO update still has one behavior-policy version.
    scenario_source_sha256 = {
        spec["network_id"]: _scenario_source_hashes(spec) for spec in specs
    }
    run_config = {
        "model_variant": MODEL_VARIANT,
        "derived_from": PARENT_MODEL_VARIANT,
        "arguments": vars(args),
        "manifest": str(manifest),
        "manifest_sha256": sha256(manifest),
        "source_v4_checkpoint": str(checkpoint),
        "source_v4_checkpoint_sha256": sha256(checkpoint),
        "networks": specs,
        "training_simulator_seeds": train_seeds,
        "teachers": {},
        "scenario_source_sha256": scenario_source_sha256,
        "training_horizon": {
            "warmup_ticks": args.warmup,
            "policy_controlled_ticks": args.rollout_decisions * args.action_interval,
            "total_simulator_ticks": (
                args.warmup + args.rollout_decisions * args.action_interval
            ),
            "partial_demand_horizon_explicitly_allowed": (
                args.allow_partial_demand_horizon
            ),
        },
        "source_code_sha256": {
            str(path): sha256(path)
            for path in sorted(Path(__file__).resolve().parent.glob("*.py"))
            if not path.name.startswith("test_")
        },
        "reward_configs": {},
        "warnings": [
            "Training rollouts are student-controlled; teachers only label the same states.",
            "Training return is not a held-out traffic validation metric.",
            "Final-test flows/networks must not appear in this manifest selection.",
        ],
    }
    _write_json(output / "run_config.json", run_config)
    started = time.perf_counter()
    history = []
    global_decisions = 0
    best_return = -float("inf")
    best_return_policy_version = None
    for update in range(1, args.updates + 1):
        transitions, rollouts = [], []
        rollout_path = output / "rollout_snapshots_update_{:04d}.jsonl".format(update)
        with RolloutSnapshotWriter(rollout_path) as snapshot_writer:
            for spec in specs:
                network_id = spec["network_id"]
                for training_seed in train_seeds:
                    context = _build_context(
                        spec, output,
                        tag="hybrid_u{:04d}_seed{}".format(
                            update, training_seed
                        ),
                        seed=training_seed, warmup=args.warmup,
                        rollout_decisions=args.rollout_decisions,
                        action_interval=args.action_interval,
                        reward_args=reward_args,
                        allow_partial_demand_horizon=(
                            args.allow_partial_demand_horizon
                        ),
                    )
                    try:
                        provenance = list(context.teacher_provenance)
                        reward_config = asdict(context.reward.config)
                        if network_id not in run_config["teachers"]:
                            run_config["teachers"][network_id] = provenance
                            run_config["reward_configs"][network_id] = reward_config
                        else:
                            if provenance != run_config["teachers"][network_id]:
                                raise RuntimeError(
                                    "teacher provenance changed for " + network_id
                                )
                            if reward_config != run_config["reward_configs"][network_id]:
                                raise RuntimeError(
                                    "reward configuration changed for " + network_id
                                )
                        rows, summary = _collect_rollout(
                            model, context, device=device,
                            policy_version=update - 1,
                            warmup=args.warmup,
                            rollout_decisions=args.rollout_decisions,
                            action_interval=args.action_interval,
                            spillback_threshold=args.spillback_threshold,
                            network_seed=training_seed,
                            gamma=args.gamma, gae_lambda=args.gae_lambda,
                            snapshot_writer=snapshot_writer,
                        )
                        transitions.extend(rows)
                        rollouts.append(summary)
                    finally:
                        # Release this World and its per-junction DQNs before
                        # loading the next network/seed.  Only tiny sidecars
                        # and disk offsets survive; graphs are reparsed lazily.
                        del context
                        gc.collect()
        if update == 1:
            _write_json(output / "run_config.json", run_config)
        macro_return = sum(row["return"] for row in rollouts) / len(rollouts)
        collected_decisions = global_decisions + len(transitions)

        # The score above belongs to theta_(update-1), which generated the
        # rollout.  Save that exact actor/critic/optimizer state before PPO
        # changes it to theta_update.  This prevents a score/checkpoint mismatch.
        if macro_return > best_return:
            best_return = macro_return
            best_return_policy_version = update - 1
            behavior_checkpoint = _checkpoint(
                model, optimizer, update=update - 1,
                policy_version=update - 1,
                checkpoint_role="behavior_policy_selected_by_training_return",
                global_decisions=collected_decisions,
                args=args, source_checkpoint=checkpoint,
                source_sha256=run_config["source_v4_checkpoint_sha256"],
                histories=history,
                reward_configs=run_config["reward_configs"],
                scenario_source_sha256=scenario_source_sha256,
            )
            behavior_checkpoint["training_return_selection"] = {
                "score": macro_return,
                "scored_policy_version": update - 1,
                "rollout_collection_update": update,
                "rollouts": rollouts,
                "warning": (
                    "training return is not held-out closed-loop validation"
                ),
            }
            _atomic_torch_save(
                behavior_checkpoint, output / "best_training_return.pt"
            )
        teacher_coefficient = _anneal(
            args.teacher_coefficient_start, args.teacher_coefficient_end,
            update - 1, args.updates,
        )
        optimization = _update_model(
            model, optimizer, transitions, device=device,
            ppo_epochs=args.ppo_epochs, batch_size=args.batch_size,
            clip_epsilon=args.clip_epsilon,
            value_coefficient=args.value_coefficient,
            entropy_coefficient=args.entropy_coefficient,
            teacher_coefficient=teacher_coefficient,
            teacher_label_smoothing=args.teacher_label_smoothing,
            actor_max_grad_norm=args.max_grad_norm,
            critic_max_grad_norm=args.critic_max_grad_norm,
            value_clip_epsilon=args.value_clip_epsilon,
            seed=args.seed + update,
        )
        global_decisions = collected_decisions
        row = {
            "update": update,
            "behavior_policy_version": update - 1,
            "updated_policy_version": update,
            "teacher_coefficient": teacher_coefficient,
            "macro_training_return": macro_return,
            "rollouts": rollouts,
            "optimization": optimization,
            "elapsed_seconds": time.perf_counter() - started,
        }
        history.append(row)
        checkpoint_payload = _checkpoint(
            model, optimizer, update=update, policy_version=update,
            checkpoint_role="post_update_last",
            global_decisions=global_decisions,
            args=args, source_checkpoint=checkpoint,
            source_sha256=run_config["source_v4_checkpoint_sha256"],
            histories=history,
            reward_configs=run_config["reward_configs"],
            scenario_source_sha256=scenario_source_sha256,
        )
        _atomic_torch_save(checkpoint_payload, output / "last.pt")
        _write_json(output / "metrics.json", {
            "complete": update == args.updates,
            "model_variant": MODEL_VARIANT,
            "completed_updates": update,
            "target_updates": args.updates,
            "best_training_return": best_return,
            "best_training_return_policy_version": best_return_policy_version,
            "history": history,
            "selection_warning": "best_training_return is not held-out closed-loop validation",
        })
        print(
            "update={} macro_training_return={:.6f} policy_loss={:.6f} "
            "teacher_ce={:.6f} teacher_coefficient={:.4f}".format(
                update, macro_return, optimization["policy_loss"],
                optimization["teacher_ce"], teacher_coefficient,
            ),
            flush=True,
        )
        if not args.keep_rollout_snapshots:
            rollout_path.unlink()
    return history


if __name__ == "__main__":
    main()
