"""CPU tests for scientific invariants, teacher alignment and loss masking."""

import copy
import unittest

import torch
from torch.nn import functional as F

from .losses import build_teacher_target, distillation_loss, estimate_q_scale
from .model import ModelConfig, UniversalSignalStudent


def small_batch():
    generator = torch.Generator().manual_seed(10)
    return {
        "states": torch.rand(1, 3, 4, 8, generator=generator),
        "history_mask": torch.ones(1, 3, dtype=torch.bool),
        "movement_mask": torch.ones(1, 4, dtype=torch.bool),
        "phase_movements": torch.tensor([[[1., 0., 1., 0.], [0., 1., 0., 1.],
                                           [1., 1., 0., 0.]]]),
        "phase_mask": torch.ones(1, 3, dtype=torch.bool),
        "movement_static": torch.rand(1, 4, 4, generator=generator),
        "topology": torch.rand(1, 7, generator=generator),
        "context": torch.tensor([[0.5, 1.0]]),
    }


def teacher_record():
    return {"phase_ids": [1, 2, 3], "phase_mask": [True, True, False],
            "teachers": [{"id": "good", "kind": "q", "values": [1., 3., 1000.],
                          "quality": 1., "scale": 2., "phase_ids": [1, 2, 3]}]}


class TransformerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(5)
        self.model = UniversalSignalStudent(ModelConfig(d_model=16, nhead=2, dropout=0.))
        self.model.eval()

    def test_movement_permutation_preserves_phase_scores(self):
        batch = small_batch()
        expected = self.model(batch)["logits"]
        permutation = torch.tensor([2, 0, 3, 1])
        changed = copy.deepcopy(batch)
        changed["states"] = batch["states"][:, :, permutation]
        changed["movement_static"] = batch["movement_static"][:, permutation]
        changed["movement_mask"] = batch["movement_mask"][:, permutation]
        changed["phase_movements"] = batch["phase_movements"][:, :, permutation]
        torch.testing.assert_close(expected, self.model(changed)["logits"], rtol=1e-5, atol=1e-6)

    def test_phase_permutation_permutes_scores(self):
        batch = small_batch()
        permutation = torch.tensor([2, 0, 1])
        changed = copy.deepcopy(batch)
        changed["phase_movements"] = batch["phase_movements"][:, permutation]
        changed["phase_mask"] = batch["phase_mask"][:, permutation]
        torch.testing.assert_close(
            self.model(batch)["logits"][:, permutation], self.model(changed)["logits"],
            rtol=1e-5, atol=1e-6,
        )

    def test_padding_does_not_change_real_actions(self):
        batch = small_batch()
        expected = self.model(batch)["logits"]
        padded = copy.deepcopy(batch)
        padded["states"] = F.pad(batch["states"], (0, 0, 0, 2, 0, 2), value=999.)
        padded["history_mask"] = F.pad(batch["history_mask"], (0, 2), value=False)
        padded["movement_mask"] = F.pad(batch["movement_mask"], (0, 2), value=False)
        padded["phase_mask"] = F.pad(batch["phase_mask"], (0, 2), value=False)
        padded["movement_static"] = F.pad(batch["movement_static"], (0, 0, 0, 2), value=999.)
        padded["phase_movements"] = F.pad(batch["phase_movements"], (0, 2, 0, 2), value=999.)
        actual = self.model(padded)["logits"]
        torch.testing.assert_close(expected, actual[:, :3], rtol=1e-5, atol=1e-6)
        self.assertTrue((actual[:, 3:] == torch.finfo(actual.dtype).min).all())
        self.assertLess(self.model.act(padded).item(), 3)

    def test_same_weights_handle_larger_unseen_shape(self):
        batch = small_batch()
        batch["states"] = torch.rand(1, 5, 7, 8)
        batch["history_mask"] = torch.ones(1, 5, dtype=torch.bool)
        batch["movement_mask"] = torch.ones(1, 7, dtype=torch.bool)
        batch["movement_static"] = torch.rand(1, 7, 4)
        batch["phase_movements"] = torch.eye(7)[None]
        batch["phase_mask"] = torch.ones(1, 7, dtype=torch.bool)
        self.assertEqual(self.model(batch)["logits"].shape, (1, 7))

    def test_real_gradients_are_finite_and_invalid_phase_never_selected(self):
        batch = small_batch()
        batch["phase_mask"][0, 0] = False
        output = self.model(batch)["logits"]
        target = torch.tensor([[0., .7, .3]])
        loss = distillation_loss(output, target, batch["phase_mask"], torch.tensor([1]))["loss"]
        loss.backward()
        grads = [p.grad for p in self.model.parameters() if p.grad is not None]
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))
        self.assertGreater(sum(float(g.abs().sum()) for g in grads), 0)
        self.assertNotEqual(self.model.act(batch).item(), 0)

    def test_all_invalid_mask_is_rejected(self):
        batch = small_batch()
        batch["phase_mask"][:] = False
        with self.assertRaises(ValueError):
            self.model(batch)


class DistillationTests(unittest.TestCase):
    def test_best_uses_quality_not_absolute_q(self):
        record = teacher_record()
        expected, _ = build_teacher_target(record)
        record["teachers"].append({"id": "bad", "kind": "q", "values": [9000., 8000., 0.],
                                   "quality": -3., "scale": 1., "phase_ids": [1, 2, 3]})
        actual, hard = build_teacher_target(record)
        torch.testing.assert_close(expected, actual)
        self.assertEqual(hard, 1)

    def test_q_offset_and_matching_scale_change_are_irrelevant(self):
        record = teacher_record()
        expected, _ = build_teacher_target(record)
        record["teachers"][0]["values"] = [17., 37., 10000.]
        record["teachers"][0]["scale"] = 20.
        torch.testing.assert_close(expected, build_teacher_target(record)[0])

    def test_teacher_action_order_must_match(self):
        record = teacher_record()
        record["teachers"][0]["phase_ids"] = [2, 1, 3]
        with self.assertRaisesRegex(ValueError, "phase_ids"):
            build_teacher_target(record)

    def test_mixture_averages_distributions_and_tie_skips_ce(self):
        record = teacher_record()
        record["teachers"] = [
            {"id": str(i), "kind": "action", "action": i, "quality": 0., "phase_ids": [1, 2, 3]}
            for i in range(2)
        ]
        target, hard = build_teacher_target(record, mode="mixture")
        torch.testing.assert_close(target, torch.tensor([.5, .5, 0.]))
        self.assertEqual(hard, -100)

    def test_constant_q_does_not_create_fake_best_action(self):
        record = teacher_record()
        record["teachers"][0]["values"] = [5., 5., 100.]
        target, hard = build_teacher_target(record)
        self.assertEqual(hard, -100)
        torch.testing.assert_close(target, torch.tensor([.5, .5, 0.]))

    def test_policy_zeros_stay_zero(self):
        record = teacher_record()
        record["teachers"][0].update(kind="policy", values=[0., 1., 0.])
        target, hard = build_teacher_target(record)
        torch.testing.assert_close(target, torch.tensor([0., 1., 0.]))
        self.assertEqual(hard, 1)

    def test_single_phase_and_padding_loss_are_finite(self):
        logits = torch.tensor([[1., -torch.inf]], requires_grad=True)
        mask = torch.tensor([[True, False]])
        result = distillation_loss(logits, torch.tensor([[1., 0.]]), mask, torch.tensor([0]))
        self.assertEqual(float(result["loss"]), 0.)
        result["loss"].backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_kl_is_zero_for_matching_distribution(self):
        target = torch.tensor([[.2, .8, 0.]])
        mask = torch.tensor([[True, True, False]])
        logits = 2 * target.clamp_min(1e-9).log()
        result = distillation_loss(logits, target, mask, temperature=2., ce_weight=0.)
        self.assertAlmostEqual(float(result["kl"]), 0., places=6)

    def test_action_only_matches_ordinary_cross_entropy(self):
        logits = torch.tensor([[.2, .7, 100.]], requires_grad=True)
        result = distillation_loss(
            logits, torch.tensor([[0., 1., 0.]]), torch.tensor([[True, True, False]]),
            torch.tensor([1]), temperature=3., ce_weight=.2, action_only=torch.tensor([True]),
        )
        expected = F.cross_entropy(logits[:, :2], torch.tensor([1]))
        torch.testing.assert_close(result["loss"], expected)
        self.assertEqual(float(result["kl"]), 0.)
        self.assertEqual(float(result["ce"]), 0.)

    def test_invalid_target_probability_is_rejected(self):
        with self.assertRaises(ValueError):
            distillation_loss(torch.zeros(1, 2), torch.tensor([[.5, .5]]),
                              torch.tensor([[True, False]]))

    def test_calibration_rms_and_floor(self):
        self.assertEqual(estimate_q_scale([[1., 3.], [10., 12.]]), 1.)
        self.assertEqual(estimate_q_scale([[1., 1.]], floor=.1), .1)


if __name__ == "__main__":
    unittest.main()
