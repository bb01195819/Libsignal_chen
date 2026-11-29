"""Integration tests for V5 rollout sidecars and one PPO update."""

import unittest
from pathlib import Path
import tempfile

import torch

from traffic_distill_comm.data import collate_graphs
from traffic_distill_comm.train import _synthetic_records

from .cityflow_evaluate import _training_horizon_mismatches
from .model import CommunicationActorCritic
from .online_train import (
    RolloutSnapshotWriter,
    SnapshotReference,
    Transition,
    _anneal,
    _assert_requested_phases_active,
    _latest_scheduled_departure,
    _load_snapshot,
    _optimizer_groups,
    _preserve_policy_rng,
    _scheduled_demand,
    _update_model,
    _validate_args,
    build_parser,
)


class OnlineTrainerTests(unittest.TestCase):
    def test_optimizer_keeps_bias_and_norm_out_of_weight_decay(self):
        model = CommunicationActorCritic()
        groups = _optimizer_groups(model, 1e-5, 2e-4, 0.01)
        self.assertEqual(len(groups), 4)
        self.assertEqual([group["lr"] for group in groups], [1e-5, 1e-5, 2e-4, 2e-4])
        self.assertEqual([group["weight_decay"] for group in groups], [0.01, 0.0, 0.01, 0.0])

    def test_rollout_snapshots_round_trip_through_disk_offsets(self):
        records = _synthetic_records(8, ["synthetic_A"])[:2]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "rollout.jsonl"
            with RolloutSnapshotWriter(path) as writer:
                references = [writer.write(record) for record in records]
            self.assertTrue(all(isinstance(item, SnapshotReference) for item in references))
            self.assertEqual([_load_snapshot(item) for item in references], records)
            self.assertGreater(path.stat().st_size, sum(item.length for item in references))

    def test_teacher_coefficient_annealing_starts_at_warm_start(self):
        self.assertEqual(_anneal(0.5, 0.05, 0, 1), 0.5)
        self.assertEqual(_anneal(0.5, 0.05, 0, 3), 0.5)
        self.assertAlmostEqual(_anneal(0.5, 0.05, 2, 3), 0.05)

    def test_teacher_construction_rng_is_isolated_from_policy_sampling(self):
        torch.manual_seed(101)
        before = torch.get_rng_state().clone()
        with _preserve_policy_rng():
            torch.rand(100)
        torch.testing.assert_close(torch.get_rng_state(), before)

    def test_scheduled_demand_matches_repeated_and_one_shot_flows(self):
        flows = [
            {"startTime": 0, "endTime": 20, "interval": 10},
            {"startTime": 5, "endTime": 5, "interval": 1},
        ]
        # CityFlow evaluates ticks before terminal_time: 0, 5, 10, 20.
        self.assertEqual(_scheduled_demand(flows, 21, 1), 4)
        self.assertEqual(_latest_scheduled_departure(flows), 20)

    def test_full_episode_and_unclipped_value_are_safe_defaults(self):
        args = build_parser().parse_args([
            "--actor-checkpoint", "fixture.pt", "--output", "fixture-output",
        ])
        self.assertEqual(args.rollout_decisions * args.action_interval, 3600)
        self.assertIsNone(args.value_clip_epsilon)
        self.assertFalse(args.allow_partial_demand_horizon)

    def test_reserved_starvation_weight_cannot_silently_do_nothing(self):
        args = build_parser().parse_args([
            "--actor-checkpoint", "fixture.pt", "--output", "fixture-output",
            "--starvation-weight", "0.1",
        ])
        with self.assertRaisesRegex(ValueError, "must remain zero"):
            _validate_args(args)

    def test_evaluator_rejects_training_horizon_drift(self):
        metadata = {
            "training_arguments": {
                "rollout_decisions": 360,
                "action_interval": 10,
                "warmup": 0,
            }
        }
        self.assertEqual(
            _training_horizon_mismatches(metadata, 3600, 10), []
        )
        mismatches = _training_horizon_mismatches(metadata, 1200, 5)
        self.assertEqual(len(mismatches), 2)

    def test_action_boundary_rejects_clearance_or_wrong_phase(self):
        class Intersection:
            yellow_phase_id = [0]

            def __init__(self, raw_phase, current_phase):
                self._current_phase = raw_phase
                self.current_phase = current_phase

        class World:
            id2intersection = {"ok": Intersection(2, 1)}

        _assert_requested_phases_active(World(), {"ok": 1})
        World.id2intersection["ok"] = Intersection(0, 1)
        with self.assertRaisesRegex(RuntimeError, "not active"):
            _assert_requested_phases_active(World(), {"ok": 1})
        World.id2intersection["ok"] = Intersection(2, 0)
        with self.assertRaisesRegex(RuntimeError, "not active"):
            _assert_requested_phases_active(World(), {"ok": 1})

    def test_one_graph_balanced_hybrid_update_is_finite(self):
        torch.manual_seed(3)
        records = _synthetic_records(3, ["synthetic_A"])[:4]
        model = CommunicationActorCritic()
        rows = []
        for index, record in enumerate(records):
            batch = collate_graphs([record], require_targets=False)
            selected = model.sample_actions(batch)
            teacher = []
            for node in record["nodes"]:
                values = node["teachers"][0]["values"]
                teacher.append(max(range(len(values)), key=values.__getitem__))
            rows.append(Transition(
                snapshot=record,
                actions=selected["actions"],
                old_log_probs=selected["log_probs"],
                old_value=float(selected["values"].item()),
                reward=-1.0,
                teacher_actions=torch.tensor(teacher, dtype=torch.long),
                teacher_valid=torch.ones(len(teacher), dtype=torch.bool),
                policy_version=0,
                network_id="synthetic_A",
                advantage=float(index) - 1.5,
                return_value=-1.0,
            ))
        optimizer = torch.optim.AdamW([
            {"params": model.actor.parameters(), "lr": 1e-4},
            {"params": model.value_head.parameters(), "lr": 1e-3},
        ])
        metrics = _update_model(
            model, optimizer, rows, device=torch.device("cpu"),
            ppo_epochs=1, batch_size=2, clip_epsilon=0.2,
            value_coefficient=0.5, entropy_coefficient=0.01,
            teacher_coefficient=0.5, teacher_label_smoothing=0.05,
            actor_max_grad_norm=0.5, critic_max_grad_norm=1.0,
            value_clip_epsilon=None, seed=7,
        )
        self.assertEqual(
            set(metrics),
            {"loss", "policy_loss", "value_loss", "entropy", "teacher_ce",
             "teacher_accuracy",
             "approx_kl", "clip_fraction", "value_clip_fraction",
             "return_mean", "value_mean", "explained_variance",
             "actor_grad_norm", "critic_grad_norm"},
        )
        self.assertTrue(all(torch.isfinite(torch.tensor(value)) for value in metrics.values()))

    def test_update_rejects_mixed_behavior_policy_versions(self):
        record = _synthetic_records(1, ["synthetic_A"])[0]
        batch = collate_graphs([record], require_targets=False)
        model = CommunicationActorCritic()
        selected = model.sample_actions(batch)
        teacher = selected["actions"].clone()
        base = dict(
            snapshot=record, actions=selected["actions"],
            old_log_probs=selected["log_probs"],
            old_value=float(selected["values"].item()), reward=-1.0,
            teacher_actions=teacher,
            teacher_valid=torch.ones_like(teacher, dtype=torch.bool),
            network_id="synthetic_A", advantage=1.0, return_value=-1.0,
        )
        rows = [Transition(policy_version=0, **base), Transition(policy_version=1, **base)]
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        with self.assertRaisesRegex(ValueError, "policy versions"):
            _update_model(
                model, optimizer, rows, device=torch.device("cpu"),
                ppo_epochs=1, batch_size=2, clip_epsilon=0.2,
                value_coefficient=0.5, entropy_coefficient=0.01,
                teacher_coefficient=0.5, teacher_label_smoothing=0.0,
                actor_max_grad_norm=0.5, critic_max_grad_norm=1.0,
                value_clip_epsilon=None, seed=0,
            )


if __name__ == "__main__":
    unittest.main()
