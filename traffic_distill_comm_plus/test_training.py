"""Optimization aids: exact ablations, sane schedules, inspectable checkpoints."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import torch

from .train import _synthetic_records, _write_jsonl, build_parser, main
from .training_utils import (auxiliary_weight, enhanced_distillation_loss,
                             graph_distillation_loss, learning_rate_multiplier)


class ScheduleTests(unittest.TestCase):
    def test_auxiliary_linear_endpoints_and_one_update(self):
        self.assertEqual(auxiliary_weight(0, 11), 0.3)
        self.assertAlmostEqual(auxiliary_weight(5, 11), 0.15)
        self.assertAlmostEqual(auxiliary_weight(10, 11), 0.0)
        self.assertEqual(auxiliary_weight(0, 1), 0.3)
        self.assertEqual(auxiliary_weight(2, 5, 0, 0), 0)

    def test_warmup_peak_and_cosine_endpoint(self):
        values = [learning_rate_multiplier(step, 10, 0.2, 0.1) for step in range(10)]
        self.assertEqual(values[:2], [0.5, 1.0])
        self.assertAlmostEqual(values[-1], 0.1)
        self.assertTrue(all(left >= right for left, right in zip(values[1:], values[2:])))
        self.assertTrue(all(0 < value <= 1 for value in values))

    def test_no_warmup_and_tiny_budgets(self):
        self.assertEqual(learning_rate_multiplier(0, 1), 1.0)
        self.assertEqual(learning_rate_multiplier(0, 2), 1.0)
        self.assertAlmostEqual(learning_rate_multiplier(1, 2), 0.1)
        self.assertEqual(learning_rate_multiplier(0, 5, 0), 1.0)
        self.assertAlmostEqual(learning_rate_multiplier(4, 5, 0), 0.1)
        self.assertTrue(all(learning_rate_multiplier(step, 3, 0.99) > 0 for step in range(3)))

    def test_invalid_schedule_arguments(self):
        for step, total in [(-1, 5), (5, 5), (0, 0), (True, 2), (0, 2.5)]:
            for function in (auxiliary_weight, learning_rate_multiplier):
                with self.subTest(function=function.__name__, step=step, total=total), self.assertRaises(ValueError):
                    function(step, total)
        for start, end in [(-0.1, 0), (0.1, float("nan"))]:
            with self.assertRaises(ValueError):
                auxiliary_weight(0, 5, start, end)
        for warmup, minimum in [(1, 0.1), (-0.1, 0.1), (0.1, 0), (0.1, 1.1), (float("nan"), 0.1)]:
            with self.assertRaises(ValueError):
                learning_rate_multiplier(0, 5, warmup, minimum)


class EnhancedLossTests(unittest.TestCase):
    def setUp(self):
        self.logits = torch.tensor([[0., 2., 10.], [1., 0., -1.], [2., 0., 5.]], requires_grad=True)
        self.local = torch.tensor([[1., 0., 2.], [-1., 2., 0.], [1., -1., 2.]], requires_grad=True)
        self.batch = {
            "teacher_target": torch.tensor([[.1, .9, 0.], [.8, .1, .1], [1., 0., 0.]]),
            "phase_mask": torch.tensor([[True, True, False], [True, True, True], [True, True, False]]),
            "graph_index": torch.tensor([0, 1, 1]),
            "hard_target": torch.tensor([1, -100, 0]),
            "action_only": torch.tensor([False, False, True]),
        }

    def test_zero_auxiliary_is_exact_main_and_ignores_local(self):
        expected = graph_distillation_loss(self.logits, **self.batch)
        actual = enhanced_distillation_loss({"logits": self.logits}, self.batch, 0)
        self.assertTrue(torch.equal(actual["loss"], expected["loss"]))
        for key, value in expected.items():
            self.assertTrue(torch.equal(actual["main_" + key], value))
            self.assertEqual(actual["auxiliary_" + key].item(), 0)
        # Deliberately nonfinite unused auxiliary outputs must have no effect.
        with_unused = enhanced_distillation_loss({"logits": self.logits, "local_logits": self.local * float("nan")}, self.batch, 0)
        self.assertTrue(torch.equal(actual["loss"], with_unused["loss"]))
        actual["loss"].backward()
        self.assertIsNone(self.local.grad)
        self.assertTrue(torch.isfinite(self.logits.grad).all())

    def test_weighted_sum_preserves_masks_action_labels_and_gradients(self):
        expected_main = graph_distillation_loss(self.logits, **self.batch)
        expected_local = graph_distillation_loss(self.local, **self.batch)
        actual = enhanced_distillation_loss({"logits": self.logits, "local_logits": self.local}, self.batch, 0.25)
        torch.testing.assert_close(actual["loss"], expected_main["loss"] + 0.25 * expected_local["loss"])
        torch.testing.assert_close(actual["auxiliary_contribution"], 0.25 * expected_local["loss"])
        actual["loss"].backward()
        for value in (self.logits, self.local):
            self.assertTrue(torch.isfinite(value.grad).all())
            self.assertGreater(value.grad.abs().sum().item(), 0)
            self.assertEqual(value.grad[~self.batch["phase_mask"]].abs().sum().item(), 0)

    def test_invalid_auxiliary_weight_is_rejected(self):
        for value in (-1, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                enhanced_distillation_loss({"logits": self.logits}, self.batch, value)


class TrainerSmokeTests(unittest.TestCase):
    def test_cli_defaults_and_ablation_switches(self):
        args = build_parser().parse_args(["--demo", "--output", "/unused"])
        self.assertEqual(args.auxiliary_weight_start, 0.3)
        self.assertEqual(args.auxiliary_weight_end, 0.0)
        self.assertFalse(args.no_lr_schedule)
        flags = ["--no-heuristic", "--legacy-communication", "--no-auxiliary-distillation", "--no-lr-schedule"]
        args = build_parser().parse_args(["--demo", "--output", "/unused"] + flags)
        self.assertTrue(args.no_heuristic and args.legacy_communication and args.no_auxiliary_distillation and args.no_lr_schedule)

    def _run_tiny(self, directory, extra):
        root = Path(directory)
        train = root / "train.jsonl"
        val = root / "val.jsonl"
        _write_jsonl(train, _synthetic_records(1, ["train_network"])[:2])
        _write_jsonl(val, _synthetic_records(2, ["val_network"])[:2])
        argv = ["--train", str(train), "--val", str(val), "--output", str(root / "output"),
                "--epochs", "2", "--batch-size", "2", "--d-model", "16", "--nhead", "4",
                "--spatial-layers", "1", "--dropout", "0", "--threads", "1"] + extra
        with contextlib.redirect_stdout(io.StringIO()):
            result = main(argv)
        checkpoint = torch.load(root / "output" / "best.pt", map_location="cpu")
        config = json.loads((root / "output" / "config.json").read_text(encoding="utf-8"))
        return result, checkpoint, config

    def test_two_update_run_logs_schedule_losses_and_checkpoint_metadata(self):
        with tempfile.TemporaryDirectory(prefix="distill-plus-train-") as directory:
            result, checkpoint, config = self._run_tiny(directory, [])
        self.assertEqual(result["global_step"], 2)
        self.assertEqual(config["schedule_config"]["total_steps"], 2)
        self.assertEqual(checkpoint["model_variant"], "phase_comm_plus_v1")
        self.assertIn("optimizer_state_dict", checkpoint)
        self.assertIn("model_state_dict", checkpoint)
        self.assertIn("communication_scale", checkpoint["model_state_dict"])
        first, last = result["history"]
        self.assertAlmostEqual(first["learning_rate_first"], 3e-4)
        self.assertAlmostEqual(last["learning_rate_last"], 3e-5)
        self.assertAlmostEqual(first["auxiliary_weight_first"], 0.3)
        self.assertEqual(last["auxiliary_weight_last"], 0.0)
        self.assertEqual(last["train_auxiliary_loss"], 0.0)
        for row in result["history"]:
            self.assertAlmostEqual(row["train_loss"], row["train_main_loss"] + row["train_auxiliary_contribution"], places=6)
            self.assertGreater(row["train_seconds"], 0)
            self.assertGreaterEqual(row["epoch_seconds"], row["train_seconds"])
            self.assertIn("macro_teacher_kl", row["validation"])
            self.assertTrue(all(isinstance(scale, float) for scale in row["communication_scales"]))

    def test_no_communication_disables_auxiliary_and_constant_lr_ablation(self):
        with tempfile.TemporaryDirectory(prefix="distill-plus-ablation-") as directory:
            result, checkpoint, config = self._run_tiny(directory, ["--no-communication", "--no-lr-schedule"])
        self.assertEqual(config["loss_config"]["auxiliary_weight_start"], 0)
        self.assertEqual(checkpoint["loss_config"]["auxiliary_weight_end"], 0)
        for row in result["history"]:
            self.assertEqual(row["train_loss"], row["train_main_loss"])
            self.assertEqual(row["train_auxiliary_loss"], 0)
            self.assertEqual(row["auxiliary_weight_first"], 0)
            self.assertEqual(row["learning_rate_first"], 3e-4)
            self.assertEqual(row["learning_rate_last"], 3e-4)
            self.assertEqual(row["communication_scales"], [0.0])


if __name__ == "__main__":
    unittest.main()
