"""Behavioral checks for conservative communication and the local queue hint."""

import copy
import unittest

import torch
import torch.nn.functional as F

from .model import CommunicationConfig, CommunicationStudent, phase_pressure_prior
from .test_model import communication_batch


def pressure_batch(queue_in, queue_out=None, occupancy_out=None):
    """One movement per phase makes physical preferences directly inspectable."""
    movements = len(queue_in)
    states = torch.zeros(1, 2, movements, 8)
    states[0, -1, :, 1] = torch.tensor(queue_in)
    states[0, -1, :, 2] = torch.tensor(queue_out if queue_out is not None else [0.] * movements)
    states[0, -1, :, 6] = torch.tensor(occupancy_out if occupancy_out is not None else [0.] * movements)
    return {
        "states": states,
        "history_mask": torch.ones(1, 2, dtype=torch.bool),
        "movement_mask": torch.ones(1, movements, dtype=torch.bool),
        "phase_mask": torch.ones(1, movements, dtype=torch.bool),
        "phase_movements": torch.eye(movements)[None],
    }


class ConservativeCommunicationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def make_model(self, **options):
        torch.manual_seed(23)
        config = dict(d_model=16, nhead=2, spatial_layers=1, dropout=0.)
        config.update(options)
        return CommunicationStudent(CommunicationConfig(**config)).eval()

    def test_cold_start_is_exact_local_policy_even_with_multiple_rounds(self):
        for rounds in (1, 3):
            with self.subTest(rounds=rounds):
                model = self.make_model(communication_rounds=rounds)
                output = model(communication_batch(), return_attention=True)
                torch.testing.assert_close(output["logits"], output["local_logits"], rtol=0, atol=0)
                torch.testing.assert_close(output["communication_scales"], torch.zeros(rounds), rtol=0, atol=0)
                self.assertGreater(float(output["incoming_attention"].sum()), 0.)
                self.assertGreater(float(output["outgoing_attention"].sum()), 0.)

    def test_first_step_trains_gate_without_random_message_weight_gradients(self):
        model = self.make_model()
        loss = F.cross_entropy(model(communication_batch())["logits"], torch.tensor([0, 1, 2]))
        loss.backward()
        self.assertTrue(torch.isfinite(model.communication_scale.grad).all())
        self.assertGreater(float(model.communication_scale.grad.abs().sum()), 1e-9)
        checked = 0
        for branch in (model.incoming, model.outgoing):
            for parameter in branch.parameters():
                if parameter.grad is not None:
                    checked += 1
                    self.assertEqual(float(parameter.grad.abs().sum()), 0.)
        self.assertGreater(checked, 0)
        self.assertGreater(float(model.local.score[0].weight.grad.abs().sum()), 1e-9)

    def test_active_gate_restores_attention_learning_and_changes_policy(self):
        model = self.make_model()
        with torch.no_grad():
            model.communication_scale.fill_(.3)
        output = model(communication_batch())
        self.assertGreater(float((output["logits"][:2] - output["local_logits"][:2]).abs().max()), 1e-6)
        F.cross_entropy(output["logits"], torch.tensor([0, 1, 2])).backward()
        for branch in (model.incoming, model.outgoing):
            self.assertGreater(float(branch.query.weight.grad.abs().sum()), 1e-9)
            self.assertGreater(float(branch.value.weight.grad.abs().sum()), 1e-9)
            self.assertTrue(torch.isfinite(branch.query.weight.grad).all())

    def test_local_hint_is_exact_additive_adjustment_and_has_learnable_scale(self):
        model = self.make_model(communication_enabled=False)
        batch = communication_batch()
        output = model(batch)
        neural_logits = model.local(batch)["logits"]
        prior = phase_pressure_prior(batch)
        torch.testing.assert_close(output["heuristic_logits"], .1 * prior)
        torch.testing.assert_close(output["logits"], neural_logits + output["heuristic_logits"])
        self.assertAlmostEqual(float(output["heuristic_scale"]), .1, places=6)
        output["heuristic_logits"].square().sum().backward()
        self.assertGreater(float(model.heuristic_scale.grad.abs()), 1e-9)

    def test_learned_scales_stay_bounded_and_disabled_diagnostics_are_zero(self):
        model = self.make_model()
        batch = communication_batch()
        with torch.no_grad():
            model.communication_scale.fill_(100)
            model.heuristic_scale.fill_(100)
        output = model(batch)
        self.assertTrue((output["communication_scales"].abs() <= 1).all())
        self.assertLessEqual(float(output["heuristic_scale"].abs()), 2.)
        self.assertTrue(torch.isfinite(output["logits"]).all())
        model.config.communication_enabled = False
        model.config.heuristic_enabled = False
        disabled = model(batch)
        self.assertEqual(float(disabled["communication_scales"].abs().sum()), 0.)
        self.assertEqual(float(disabled["heuristic_scale"]), 0.)
        self.assertEqual(float(disabled["heuristic_logits"].abs().sum()), 0.)
        torch.testing.assert_close(disabled["logits"], model.local(batch)["logits"], rtol=0, atol=0)

    def test_legacy_flags_match_original_model_with_identical_weights(self):
        # The original package is imported only for this regression test, never
        # as a dependency of the new model, training or inference implementation.
        from traffic_distill_comm.model import CommunicationConfig as OriginalConfig
        from traffic_distill_comm.model import CommunicationStudent as OriginalModel

        original = OriginalModel(OriginalConfig(
            d_model=16, nhead=2, spatial_layers=1, dropout=0., communication_rounds=2,
        )).eval()
        model = self.make_model(communication_rounds=2, heuristic_enabled=False,
                                residual_communication=False)
        incompatible = model.load_state_dict(original.state_dict(), strict=False)
        self.assertEqual(set(incompatible.missing_keys), {"communication_scale", "heuristic_scale"})
        self.assertFalse(incompatible.unexpected_keys)
        batch = communication_batch()
        expected = original(batch, return_attention=True)
        actual = model(batch, return_attention=True)
        for key in ("logits", "local_logits", "incoming_attention", "outgoing_attention"):
            torch.testing.assert_close(expected[key], actual[key], rtol=0, atol=0)


class PressureHintTests(unittest.TestCase):
    def test_prefers_more_upstream_queue_and_less_downstream_queue(self):
        demand = phase_pressure_prior(pressure_batch([.8, .2]))
        torch.testing.assert_close(demand, torch.tensor([[.3, -.3]]))
        blocked = phase_pressure_prior(pressure_batch([.8, .8], [.1, .7]))
        torch.testing.assert_close(blocked, torch.tensor([[.3, -.3]]))

    def test_spillback_penalty_reduces_preference_toward_occupied_exit(self):
        batch = pressure_batch([.8, .8], [.1, .1], [0., 1.])
        torch.testing.assert_close(phase_pressure_prior(batch, spillback_weight=0), torch.zeros(1, 2))
        torch.testing.assert_close(phase_pressure_prior(batch), torch.tensor([[.2, -.2]]))

    def test_single_legal_phase_and_equal_pressures_add_no_arbitrary_preference(self):
        equal = pressure_batch([.5, .5, .5])
        torch.testing.assert_close(phase_pressure_prior(equal), torch.zeros(1, 3))
        single = pressure_batch([.1, 100., 5.])
        single["phase_mask"][:] = torch.tensor([[False, True, False]])
        torch.testing.assert_close(phase_pressure_prior(single), torch.zeros(1, 3))

    def test_hint_is_bounded_legal_centered_and_masks_illegal_candidate(self):
        batch = pressure_batch([100., 0., 0.], [0., 100., 0.])
        torch.testing.assert_close(phase_pressure_prior(batch), torch.tensor([[1., -1., 0.]]))
        hint = phase_pressure_prior(batch)
        self.assertLessEqual(float(hint.abs().max()), 1.)
        self.assertAlmostEqual(float(hint.sum()), 0., places=6)
        batch["phase_mask"][0, 2] = False
        batch["states"][0, -1, 2, 1] = 10000.
        torch.testing.assert_close(phase_pressure_prior(batch), torch.tensor([[1., -1., 0.]]))

    def test_history_uses_last_real_frame_and_nan_padding_is_inert(self):
        batch = pressure_batch([.9, .1], [.1, .1], [.2, .2])
        expected = phase_pressure_prior(batch)
        batch["states"][:, 0] = 1000.
        torch.testing.assert_close(phase_pressure_prior(batch), expected, rtol=0, atol=0)
        padded = copy.deepcopy(batch)
        padded["states"] = F.pad(batch["states"], (0, 0, 0, 2, 0, 2), value=float("nan"))
        padded["history_mask"] = F.pad(batch["history_mask"], (0, 2), value=False)
        padded["movement_mask"] = F.pad(batch["movement_mask"], (0, 2), value=False)
        padded["phase_mask"] = F.pad(batch["phase_mask"], (0, 2), value=False)
        padded["phase_movements"] = F.pad(batch["phase_movements"], (0, 2, 0, 2), value=float("nan"))
        actual = phase_pressure_prior(padded)
        torch.testing.assert_close(actual[:, :2], expected, rtol=0, atol=0)
        self.assertEqual(float(actual[:, 2:].abs().sum()), 0.)
        self.assertTrue(torch.isfinite(actual).all())

    def test_movement_permutation_and_phase_permutation_preserve_physical_hint(self):
        batch = communication_batch()
        expected = phase_pressure_prior(batch)
        changed = copy.deepcopy(batch)
        movement_order = torch.tensor([2, 0, 3, 1])
        changed["states"] = batch["states"][:, :, movement_order]
        changed["movement_mask"] = batch["movement_mask"][:, movement_order]
        changed["phase_movements"] = batch["phase_movements"][:, :, movement_order]
        torch.testing.assert_close(phase_pressure_prior(changed), expected)
        phase_order = torch.tensor([1, 2, 0])
        changed["phase_movements"] = changed["phase_movements"][:, phase_order]
        changed["phase_mask"] = batch["phase_mask"][:, phase_order]
        torch.testing.assert_close(phase_pressure_prior(changed), expected[:, phase_order])


if __name__ == "__main__":
    unittest.main()
