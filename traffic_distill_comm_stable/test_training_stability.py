import json
import tempfile
from pathlib import Path
import unittest

import torch

from .training_utils import (
    EarlyStopper,
    ExponentialMovingAverage,
    ScenarioRoundRobinSampler,
    add_robust_validation_metrics,
    scenario_loss_baselines,
    smooth_action_targets,
)


class StableTrainingUtilityTests(unittest.TestCase):
    def test_round_robin_is_without_replacement_and_deterministic(self):
        records = [
            {"network_id": "A", "flow_id": "f"},
            {"network_id": "A", "flow_id": "f"},
            {"network_id": "B", "flow_id": "f"},
            {"network_id": "B", "flow_id": "f"},
        ]
        first = ScenarioRoundRobinSampler(records, seed=7)
        second = ScenarioRoundRobinSampler(records, seed=7)
        order = list(first)
        self.assertEqual(order, list(second))
        self.assertEqual(sorted(order), list(range(4)))
        self.assertNotEqual(records[order[0]]["network_id"], records[order[1]]["network_id"])
        unequal = records[:2] + [
            {"network_id": "A", "flow_id": "f"},
            {"network_id": "B", "flow_id": "f"},
        ]
        unequal_order = list(ScenarioRoundRobinSampler(unequal, seed=1))
        self.assertEqual(sorted(unequal_order), list(range(4)))
        self.assertNotEqual(unequal[unequal_order[0]]["network_id"], unequal[unequal_order[1]]["network_id"])

    def test_label_smoothing_only_changes_action_rows(self):
        target = torch.tensor([[1.0, 0.0, 0.0], [0.2, 0.8, 0.0]])
        mask = torch.tensor([[True, True, False], [True, True, False]])
        result = smooth_action_targets(target, mask, torch.tensor([True, False]), 0.1)
        self.assertTrue(torch.allclose(result[0], torch.tensor([0.95, 0.05, 0.0])))
        self.assertTrue(torch.equal(result[1], target[1]))
        self.assertTrue(torch.allclose(result.sum(-1), torch.ones(2)))

    def test_ema_swaps_and_restores_model(self):
        model = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            model.weight.fill_(0.0)
        ema = ExponentialMovingAverage(model, decay=0.5)
        with torch.no_grad():
            model.weight.fill_(2.0)
        ema.update(model)
        with ema.average_parameters(model):
            self.assertEqual(float(model.weight.item()), 1.0)
        self.assertEqual(float(model.weight.item()), 2.0)

    def test_robust_score_normalizes_scenario_scale(self):
        validation = {
            "macro_teacher_kl": 1.0,
            "macro_teacher_agreement": 0.5,
            "scenarios": [
                {"network_id": "A", "flow_id": "f", "teacher_kl": 0.5},
                {"network_id": "B", "flow_id": "f", "teacher_kl": 1.5},
            ],
        }
        baselines = {("A", "f"): 1.0, ("B", "f"): 3.0}
        value = add_robust_validation_metrics(validation, 0.25, baselines)
        self.assertAlmostEqual(value["robust_selection_score"], 0.625)
        self.assertEqual(value["worst_scenario"]["network_id"], "B")
        self.assertEqual(value["worst_normalized_scenario"]["network_id"], "A")
        self.assertEqual(scenario_loss_baselines(validation)[("B", "f")], 1.5)

    def test_early_stopping_respects_minimum_epoch(self):
        stopper = EarlyStopper(patience=2, minimum_epochs=4, relative_delta=0.01)
        self.assertFalse(stopper.update(1.0, 1))
        self.assertFalse(stopper.update(0.999, 2))
        self.assertFalse(stopper.update(0.998, 3))
        self.assertFalse(stopper.update(0.997, 4))
        self.assertTrue(stopper.update(0.996, 5))


class StableTrainerSmokeTest(unittest.TestCase):
    def test_demo_saves_reloadable_best_last_and_candidates(self):
        from .train import main

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "run"
            result = main([
                "--demo", "--epochs", "3", "--minimum-epochs", "2",
                "--early-stopping-patience", "0", "--batch-size", "12",
                "--d-model", "16", "--nhead", "2", "--spatial-layers", "1",
                "--temporal-layers", "1", "--phase-layers", "1",
                "--top-k", "2", "--output", str(output),
            ])
            self.assertEqual(result["completed_epochs"], 3)
            for name in ("best.pt", "last.pt", "metrics.json", "config.json"):
                self.assertTrue((output / name).is_file())
            checkpoint = torch.load(output / "best.pt", map_location="cpu")
            self.assertEqual(checkpoint["deployment_weights"], "exponential_moving_average")
            self.assertIn("raw_model_state_dict", checkpoint)
            from .model import CommunicationConfig, CommunicationStudent
            reloaded = CommunicationStudent(CommunicationConfig(**checkpoint["model_config"]))
            reloaded.load_state_dict(checkpoint["model_state_dict"], strict=True)
            from .policy import CommunicationPolicy
            policy = CommunicationPolicy.from_checkpoint(output / "best.pt", object())
            self.assertFalse(policy.model.training)
            invalid = dict(checkpoint, model_variant="phase_comm_v2")
            invalid_path = output / "invalid_variant.pt"
            torch.save(invalid, invalid_path)
            with self.assertRaisesRegex(ValueError, "phase_comm_stable_v1"):
                CommunicationPolicy.from_checkpoint(invalid_path, object())
            config = json.loads((output / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(len(config["data_files"]["train"]["sha256"]), 64)
            self.assertIn("model.py", config["implementation_source_sha256"]["traffic_distill_comm"])
            from .data import GraphJSONLDataset
            indexed = GraphJSONLDataset(output / "synthetic_train.jsonl")
            self.assertNotIn("nodes", indexed.records[0])
            self.assertIn("nodes", indexed[0])
            indexed.close()
            self.assertEqual(len(list(output.glob("candidate_epoch_*.pt"))), 2)

    def test_cityflow_wrapper_rejects_bad_stability_args_before_collection(self):
        from .cityflow_train import main

        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "ema_decay"):
                main(["--output", str(Path(temporary) / "run"), "--ema-decay", "1.0"])


if __name__ == "__main__":
    unittest.main()
