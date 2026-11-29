"""Unit tests for the V5 actor/centralized-critic boundary.

These tests use small tensors only.  They do not launch CityFlow and make no
claim about traffic performance.
"""

import copy
from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest

import torch
from torch.distributions import Categorical

from traffic_distill_comm.model import CommunicationStudent

from . import FEATURE_SCHEMA, PARENT_MODEL_VARIANT
from .model import (
    CentralizedGraphValueHead,
    CommunicationActor,
    CommunicationActorCritic,
    CommunicationConfig,
    load_v4_ema_actor_checkpoint,
)


def hybrid_batch():
    generator = torch.Generator().manual_seed(13)
    incidence = torch.tensor(
        [
            [[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0], [1.0, 1.0, 0.0, 0.0]],
            [[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 1.0, 0.0], [0.0, 0.0, 1.0, 1.0]],
            [[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0], [1.0, 0.0, 0.0, 1.0]],
        ]
    )
    states = torch.rand(3, 2, 4, 8, generator=generator)
    states[:, :, :, 0] = incidence[:, None, 0, :]
    return {
        "states": states,
        "history_mask": torch.ones(3, 2, dtype=torch.bool),
        "movement_mask": torch.ones(3, 4, dtype=torch.bool),
        "movement_static": torch.rand(3, 4, 4, generator=generator),
        "phase_movements": incidence,
        "phase_mask": torch.ones(3, 3, dtype=torch.bool),
        "topology": torch.rand(3, 7, generator=generator),
        "context": torch.rand(3, 2, generator=generator),
        "current_phase_mask": torch.tensor([[True, False, False]] * 3),
        "current_phase_known": torch.ones(3, dtype=torch.bool),
        "graph_index": torch.tensor([0, 0, 1]),
        "edge_index": torch.tensor(
            [
                [0, 1, 0, 0],
                [0, 1, 0, 1],
                [0, 1, 1, 0],
                [0, 1, 2, 2],
            ]
        ),
        "edge_features": torch.tensor(
            [
                [1.0, 1.0, 1.0, 1.0, 1.0, 0.1, 0.2, 0.1],
                [1.0, 0.0, 0.0, 1.0, 1.0, 0.1, 0.2, 0.1],
                [0.0, 1.0, 0.0, 1.0, 1.0, 0.1, 0.2, 0.1],
                [1.0, 1.0, 1.0, 1.0, 1.0, 0.1, 0.2, 0.1],
            ]
        ),
    }


def small_config(dropout=0.0):
    return CommunicationConfig(
        d_model=16,
        nhead=2,
        temporal_layers=1,
        spatial_layers=1,
        phase_layers=1,
        dropout=dropout,
    )


def v4_checkpoint(actor, config):
    state = {name: value.detach().clone() for name, value in actor.state_dict().items()}
    config_dict = asdict(config)
    return {
        "model_state_dict": state,
        "ema_state_dict": {
            "decay": 0.995,
            "shadow": {name: value.detach().clone() for name, value in state.items()},
        },
        "model_config": config_dict,
        "feature_schema": FEATURE_SCHEMA,
        "model_variant": PARENT_MODEL_VARIANT,
        "deployment_weights": "exponential_moving_average",
        "epoch": 7,
        "global_step": 42,
        "run_config": {
            "model_variant": PARENT_MODEL_VARIANT,
            "feature_schema": FEATURE_SCHEMA,
            "model_config": config_dict,
            "deployment_weights": "EMA",
        },
    }


class CommunicationActorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_actor_state_and_logits_are_exactly_v4_compatible(self):
        torch.manual_seed(9)
        original = CommunicationStudent(small_config()).eval()
        actor = CommunicationActor(small_config()).eval()
        self.assertEqual(set(original.state_dict()), set(actor.state_dict()))
        actor.load_state_dict(original.state_dict(), strict=True)
        expected = original(hybrid_batch(), return_attention=True)
        actual = actor(hybrid_batch(), return_attention=True)
        for key in (
            "logits",
            "local_logits",
            "incoming_attention",
            "outgoing_attention",
            "incoming_null_attention",
            "outgoing_null_attention",
        ):
            torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)
        self.assertEqual(tuple(actual["local_phase_latent"].shape), (3, 3, 16))
        self.assertEqual(tuple(actual["communicated_phase_latent"].shape), (3, 3, 16))

    def test_masked_categorical_sampling_and_greedy_deployment_are_legal(self):
        torch.manual_seed(11)
        model = CommunicationActorCritic(small_config()).eval()
        batch = hybrid_batch()
        batch["phase_mask"][0] = torch.tensor([False, True, False])
        with torch.no_grad():
            forward = model(batch)
            distribution = Categorical(
                logits=forward["logits"].masked_fill(
                    ~batch["phase_mask"], -torch.inf
                )
            )
        torch.manual_seed(123)
        expected_sample = distribution.sample()
        torch.manual_seed(123)
        sampled = model.sample_actions(batch)
        torch.testing.assert_close(sampled["actions"], expected_sample)
        torch.testing.assert_close(
            sampled["log_probs"], distribution.log_prob(expected_sample)
        )
        self.assertTrue(
            batch["phase_mask"].gather(1, sampled["actions"][:, None]).all()
        )
        self.assertEqual(int(sampled["actions"][0]), 1)
        greedy = model.greedy_actions(batch)
        torch.testing.assert_close(greedy["actions"], forward["logits"].argmax(-1))
        torch.testing.assert_close(model.act(batch, deterministic=True)["actions"], greedy["actions"])
        self.assertEqual(tuple(sampled["values"].shape), (2,))

    def test_evaluate_actions_disables_dropout_but_keeps_gradients(self):
        torch.manual_seed(17)
        model = CommunicationActorCritic(small_config(dropout=0.4)).train()
        batch = hybrid_batch()
        actions = model.greedy_actions(batch)["actions"]
        first = model.evaluate_actions(batch, actions)
        second = model.evaluate_actions(batch, actions)
        torch.testing.assert_close(first["logits"], second["logits"], atol=0, rtol=0)
        torch.testing.assert_close(first["log_probs"], second["log_probs"], atol=0, rtol=0)
        loss = -first["log_probs"].mean() + first["values"].square().mean()
        loss.backward()
        self.assertTrue(any(parameter.grad is not None for parameter in model.actor.parameters()))
        self.assertTrue(any(parameter.grad is not None for parameter in model.value_head.parameters()))
        self.assertTrue(model.actor.training)

    def test_evaluate_actions_rejects_illegal_action(self):
        model = CommunicationActorCritic(small_config()).eval()
        batch = hybrid_batch()
        batch["phase_mask"][0, 2] = False
        with self.assertRaisesRegex(ValueError, "legal phases"):
            model.evaluate_actions(batch, torch.tensor([2, 0, 0]))

    def test_critic_gradient_is_isolated_from_actor_by_default(self):
        torch.manual_seed(23)
        model = CommunicationActorCritic(small_config()).eval()
        model.zero_grad(set_to_none=True)
        model(hybrid_batch())["values"].square().sum().backward()
        self.assertTrue(
            all(parameter.grad is None for parameter in model.actor.parameters())
        )
        self.assertTrue(
            any(parameter.grad is not None for parameter in model.value_head.parameters())
        )


class CentralizedGraphValueHeadTests(unittest.TestCase):
    def test_pool_is_legal_phase_mean_then_graph_mean_and_max(self):
        head = CentralizedGraphValueHead(d_model=2)
        latent = torch.tensor(
            [
                [[1.0, 2.0], [3.0, 4.0], [float("nan"), float("nan")]],
                [[5.0, 0.0], [float("nan"), float("nan")], [7.0, 2.0]],
                [[2.0, 8.0], [4.0, 6.0], [100.0, 100.0]],
            ]
        )
        mask = torch.tensor(
            [[True, True, False], [True, False, True], [True, True, False]]
        )
        graph_index = torch.tensor([0, 0, 1])
        pooled = head.pool(latent, mask, graph_index)
        expected_nodes = torch.tensor([[2.0, 3.0], [6.0, 1.0], [3.0, 7.0]])
        expected_graphs = torch.tensor(
            [[4.0, 2.0, 6.0, 3.0], [3.0, 7.0, 3.0, 7.0]]
        )
        torch.testing.assert_close(pooled["node_latent"], expected_nodes)
        torch.testing.assert_close(pooled["graph_latent"], expected_graphs)

    def test_values_are_invariant_to_node_order_within_graphs(self):
        torch.manual_seed(31)
        head = CentralizedGraphValueHead(d_model=4).eval()
        latent = torch.randn(5, 3, 4)
        mask = torch.tensor(
            [
                [True, True, False],
                [True, False, False],
                [True, True, True],
                [True, True, False],
                [True, False, True],
            ]
        )
        graph_index = torch.tensor([0, 0, 0, 1, 1])
        expected = head(latent, mask, graph_index)
        permutation = torch.tensor([2, 0, 1, 4, 3])
        actual = head(
            latent[permutation], mask[permutation], graph_index[permutation]
        )
        torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-6)

    def test_value_does_not_use_actor_logits(self):
        torch.manual_seed(37)
        model = CommunicationActorCritic(small_config()).eval()
        batch = hybrid_batch()
        before = model(batch)
        with torch.no_grad():
            model.actor.local.score[-1].bias.add_(20.0)
        after = model(batch)
        self.assertGreater(float((before["logits"] - after["logits"]).abs().max()), 1.0)
        torch.testing.assert_close(before["values"], after["values"], atol=0, rtol=0)


class V4CheckpointLoadingTests(unittest.TestCase):
    def test_loads_only_exact_v4_ema_actor_and_preserves_logits(self):
        torch.manual_seed(43)
        config = small_config()
        original = CommunicationStudent(config).eval()
        checkpoint = v4_checkpoint(original, config)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "v4.pt"
            torch.save(checkpoint, path)
            loaded = load_v4_ema_actor_checkpoint(
                path, value_hidden_dim=9
            ).eval()
        expected = original(hybrid_batch())["logits"]
        actual = loaded(hybrid_batch())["logits"]
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        self.assertEqual(loaded.value_head.hidden_dim, 9)
        self.assertEqual(
            loaded.loaded_actor_provenance["model_variant"], PARENT_MODEL_VARIANT
        )
        self.assertEqual(loaded.loaded_actor_provenance["epoch"], 7)

    def test_rejects_false_provenance_ema_mismatch_and_wrong_shape(self):
        torch.manual_seed(47)
        config = small_config()
        actor = CommunicationStudent(config)
        valid = v4_checkpoint(actor, config)
        cases = []

        wrong_variant = copy.deepcopy(valid)
        wrong_variant["model_variant"] = "phase_comm_plus_v1"
        cases.append((wrong_variant, "model_variant"))

        raw_deployment = copy.deepcopy(valid)
        raw_deployment["deployment_weights"] = "raw"
        cases.append((raw_deployment, "EMA weights"))

        false_ema = copy.deepcopy(valid)
        first_name = next(iter(false_ema["model_state_dict"]))
        false_ema["ema_state_dict"]["shadow"][first_name].add_(1.0)
        cases.append((false_ema, "not the recorded EMA shadow"))

        wrong_shape = copy.deepcopy(valid)
        shaped_name = next(
            name
            for name, value in wrong_shape["model_state_dict"].items()
            if value.ndim and value.shape[0] > 1
        )
        wrong_shape["model_state_dict"][shaped_name] = wrong_shape[
            "model_state_dict"
        ][shaped_name][:-1]
        wrong_shape["ema_state_dict"]["shadow"][shaped_name] = wrong_shape[
            "ema_state_dict"
        ]["shadow"][shaped_name][:-1]
        cases.append((wrong_shape, "shape mismatch"))

        with tempfile.TemporaryDirectory() as temporary:
            for index, (checkpoint, message) in enumerate(cases):
                with self.subTest(message=message):
                    path = Path(temporary) / "invalid_{}.pt".format(index)
                    torch.save(checkpoint, path)
                    with self.assertRaisesRegex(ValueError, message):
                        CommunicationActorCritic.from_v4_checkpoint(path)


if __name__ == "__main__":
    unittest.main()
