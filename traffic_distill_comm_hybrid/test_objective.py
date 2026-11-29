"""Unit tests for graph-balanced hybrid objectives and traffic reward."""

import math
import unittest

import torch

from .objective import (
    TrafficOutcomeReward,
    TrafficRewardConfig,
    action_teacher_ce,
    generalized_advantage_estimate,
    graph_mean,
    hybrid_total_loss,
    masked_policy_entropy,
    ppo_clipped_loss,
    traffic_outcome_reward,
    value_loss,
)


class GraphObjectiveTests(unittest.TestCase):
    def test_graph_mean_does_not_overweight_large_network(self):
        values = torch.tensor([2.0, 8.0, 8.0, 8.0])
        graph_index = torch.tensor([0, 1, 1, 1])
        torch.testing.assert_close(graph_mean(values, graph_index), torch.tensor(5.0))
        self.assertNotEqual(float(graph_mean(values, graph_index)), float(values.mean()))

    def test_graph_mean_optional_labels_omit_empty_graphs(self):
        values = torch.tensor([2.0, 5.0, 7.0])
        graph_index = torch.tensor([0, 1, 1])
        valid = torch.tensor([False, True, False])
        torch.testing.assert_close(graph_mean(values, graph_index, valid), torch.tensor(5.0))
        with self.assertRaisesRegex(ValueError, "at least one valid"):
            graph_mean(values, graph_index, torch.zeros(3, dtype=torch.bool))

    def test_ppo_clips_per_node_then_balances_graphs(self):
        ratios = torch.tensor([1.0, 2.0, 2.0, 2.0])
        new_log_prob = ratios.log().requires_grad_()
        old_log_prob = torch.zeros(4)
        advantage = torch.ones(4)
        graph_index = torch.tensor([0, 1, 1, 1])
        result = ppo_clipped_loss(
            new_log_prob, old_log_prob, advantage, graph_index, clip_epsilon=0.2
        )
        # graph 0 contributes -1; graph 1 contributes -1.2, regardless of size.
        torch.testing.assert_close(result["loss"], torch.tensor(-1.1))
        torch.testing.assert_close(result["clip_fraction"], torch.tensor(0.5))
        self.assertGreaterEqual(float(result["approx_kl"]), 0.0)
        result["loss"].backward()
        self.assertTrue(torch.isfinite(new_log_prob.grad).all())

    def test_ppo_negative_advantage_uses_lower_clipped_bound(self):
        ratio = torch.tensor([0.5])
        result = ppo_clipped_loss(
            ratio.log(), torch.zeros(1), -torch.ones(1), torch.tensor([0]), 0.2
        )
        # min(-0.5, -0.8) = -0.8, and PPO minimizes its negation.
        torch.testing.assert_close(result["loss"], torch.tensor(0.8))

    def test_ppo_rejects_misalignment_and_overflow(self):
        with self.assertRaisesRegex(ValueError, "int64"):
            ppo_clipped_loss(
                torch.zeros(1), torch.zeros(1), torch.ones(1), torch.tensor([0.0])
            )
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            ppo_clipped_loss(
                torch.tensor([1000.0]), torch.zeros(1), torch.ones(1), torch.tensor([0])
            )

    def test_value_loss_is_graph_balanced_and_can_clip(self):
        graph_index = torch.tensor([0, 1, 1, 1])
        result = value_loss(
            torch.tensor([1.0, 3.0, 3.0, 3.0]), torch.zeros(4), graph_index
        )
        # Half MSE: graph losses are .5 and 4.5.
        torch.testing.assert_close(result["loss"], torch.tensor(2.5))

        clipped = value_loss(
            torch.tensor([2.0]), torch.tensor([3.0]), torch.tensor([0]),
            old_values=torch.tensor([0.0]), clip_epsilon=1.0,
        )
        # max((2-3)^2, (1-3)^2) / 2
        torch.testing.assert_close(clipped["loss"], torch.tensor(2.0))
        torch.testing.assert_close(clipped["value_clip_fraction"], torch.tensor(1.0))
        with self.assertRaisesRegex(ValueError, "supplied together"):
            value_loss(
                torch.zeros(1), torch.zeros(1), torch.tensor([0]),
                old_values=torch.zeros(1),
            )

    def test_value_loss_directly_averages_centralized_graph_values(self):
        result = value_loss(torch.tensor([1.0, 3.0]), torch.zeros(2))
        # One critic prediction per graph: mean(.5 * [1^2, 3^2]).
        torch.testing.assert_close(result["loss"], torch.tensor(2.5))
        clipped = value_loss(
            torch.tensor([2.0, 0.0]), torch.tensor([3.0, 0.0]),
            old_values=torch.tensor([0.0, 0.0]), clip_epsilon=1.0,
        )
        torch.testing.assert_close(clipped["loss"], torch.tensor(1.0))

    def test_entropy_uses_only_legal_actions_and_balances_graphs(self):
        logits = torch.tensor([[0.0, 0.0], [0.0, 99.0], [-3.0, 12.0]])
        mask = torch.tensor([[True, True], [True, False], [False, True]])
        entropy = masked_policy_entropy(logits, mask, torch.tensor([0, 1, 1]))
        torch.testing.assert_close(entropy, torch.tensor(math.log(2.0) / 2), atol=1e-6, rtol=0)

    def test_action_teacher_ce_masks_illegal_phases_and_smooths_legal_only(self):
        logits = torch.tensor([
            [2.0, 0.0, 100.0],
            [0.0, 2.0, -100.0],
            [0.0, 2.0, 100.0],
        ], requires_grad=True)
        mask = torch.tensor([
            [True, True, False],
            [True, True, False],
            [True, True, False],
        ])
        actions = torch.tensor([0, 0, 0])
        graph_index = torch.tensor([0, 1, 1])
        result = action_teacher_ce(
            logits, actions, mask, graph_index, label_smoothing=0.1
        )
        log_prob = torch.log_softmax(logits[:, :2], -1)
        expected_per_node = 0.9 * -log_prob[:, 0] + 0.1 * -log_prob.mean(-1)
        expected = (expected_per_node[:1].mean() + expected_per_node[1:].mean()) / 2
        torch.testing.assert_close(result["loss"], expected)
        result["loss"].backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        torch.testing.assert_close(logits.grad[:, 2], torch.zeros(3))

    def test_action_teacher_ce_supports_strict_missing_sentinel(self):
        logits = torch.zeros(3, 2)
        mask = torch.ones(3, 2, dtype=torch.bool)
        result = action_teacher_ce(
            logits, torch.tensor([0, -100, 1]), mask, torch.tensor([0, 0, 1])
        )
        torch.testing.assert_close(result["loss"], torch.tensor(math.log(2.0)))
        with self.assertRaisesRegex(ValueError, "match teacher_valid"):
            action_teacher_ce(
                logits, torch.tensor([0, -100, 1]), mask, torch.tensor([0, 0, 1]),
                teacher_valid=torch.ones(3, dtype=torch.bool),
            )
        with self.assertRaisesRegex(ValueError, "legal phase"):
            action_teacher_ce(
                logits, torch.tensor([0, 1, 1]),
                torch.tensor([[True, True], [True, False], [True, True]]),
                torch.tensor([0, 0, 1]),
            )

    def test_hybrid_total_loss_has_explicit_signs_and_weights(self):
        policy = torch.tensor(2.0, requires_grad=True)
        value = torch.tensor(4.0, requires_grad=True)
        entropy = torch.tensor(3.0, requires_grad=True)
        teacher = torch.tensor(5.0, requires_grad=True)
        result = hybrid_total_loss(
            policy, value, entropy, teacher,
            value_coefficient=0.5,
            entropy_coefficient=0.1,
            teacher_coefficient=0.25,
        )
        torch.testing.assert_close(result["loss"], torch.tensor(4.95))
        result["loss"].backward()
        torch.testing.assert_close(policy.grad, torch.tensor(1.0))
        torch.testing.assert_close(value.grad, torch.tensor(0.5))
        torch.testing.assert_close(entropy.grad, torch.tensor(-0.1))
        torch.testing.assert_close(teacher.grad, torch.tensor(0.25))


class GeneralizedAdvantageTests(unittest.TestCase):
    def test_termination_blocks_bootstrap_but_truncation_keeps_it(self):
        rewards = torch.tensor([[1.0, 1.0], [2.0, 2.0]])
        values = torch.tensor([[0.0, 0.0], [0.0, 0.0], [10.0, 10.0]])
        terminated = torch.tensor([[False, False], [True, False]])
        truncated = torch.tensor([[False, False], [False, True]])
        advantages, returns = generalized_advantage_estimate(
            rewards, values, terminated, truncated, gamma=1.0, gae_lambda=1.0
        )
        expected = torch.tensor([[3.0, 13.0], [2.0, 12.0]])
        torch.testing.assert_close(advantages, expected)
        torch.testing.assert_close(returns, expected)

    def test_gae_stops_recursion_at_a_boundary(self):
        rewards = torch.tensor([[0.0], [1.0], [100.0]])
        values = torch.zeros(4, 1)
        terminated = torch.tensor([[False], [False], [False]])
        truncated = torch.tensor([[False], [True], [False]])
        with self.assertRaisesRegex(ValueError, "requires.*next_values"):
            generalized_advantage_estimate(
                rewards, values, terminated, truncated,
                gamma=1.0, gae_lambda=1.0,
            )
        next_values = torch.tensor([[0.0], [5.0], [0.0]])
        advantages, _ = generalized_advantage_estimate(
            rewards, values, terminated, truncated, next_values,
            gamma=1.0, gae_lambda=1.0,
        )
        # t=1 bootstraps from its final observation value 5, while t=2 may
        # belong to the reset episode and cannot leak backward past t=1.
        torch.testing.assert_close(advantages[:, 0], torch.tensor([6.0, 6.0, 100.0]))

    def test_gae_rejects_bad_boundaries_and_shapes(self):
        rewards = torch.zeros(1, 1)
        values = torch.zeros(2, 1)
        both = torch.ones(1, 1, dtype=torch.bool)
        with self.assertRaisesRegex(ValueError, "both"):
            generalized_advantage_estimate(rewards, values, both, both)
        with self.assertRaisesRegex(ValueError, r"time \+ 1"):
            generalized_advantage_estimate(
                rewards, torch.zeros(1, 1), torch.zeros(1, 1, dtype=torch.bool)
            )
        with self.assertRaisesRegex(ValueError, r"time \+ 1"):
            generalized_advantage_estimate(
                rewards, torch.zeros(2, 1, dtype=torch.float64),
                torch.zeros(1, 1, dtype=torch.bool),
            )


class TrafficOutcomeRewardTests(unittest.TestCase):
    def setUp(self):
        self.config = TrafficRewardConfig(
            eligible_demand_normalizer=100,
            queue_normalizer=20,
            spillback_normalizer=2,
            starvation_normalizer=4,
            decision_interval_seconds=10,
            backlog_weight=1,
            queue_weight=2,
            spillback_weight=3,
            starvation_weight=4,
            terminal_unfinished_weight=5,
        )

    def test_pure_reward_charges_backlog_and_terminal_unfinished(self):
        result = traffic_outcome_reward(
            self.config,
            eligible=80,
            completed=60,
            queue=10,
            spillback=1,
            starvation=2,
            terminal=True,
        )
        # Normalized components are .2, .5, .5, .5.  Dense cost is
        # 10*(.2 + 2*.5 + 3*.5 + 4*.5) = 47; terminal cost is 5*.2 = 1.
        self.assertAlmostEqual(result.total_cost, 48.0)
        self.assertAlmostEqual(result.reward, -48.0)
        self.assertAlmostEqual(result.terminal_unfinished_cost, 1.0)
        self.assertEqual(result.backlog, 20)
        self.assertEqual(result.as_dict()["reward"], -48.0)

    def test_fewer_completions_cannot_improve_reward(self):
        common = dict(queue=0, spillback=0, starvation=0, terminal=True)
        better = traffic_outcome_reward(
            self.config, eligible=100, completed=90, **common
        )
        stranded = traffic_outcome_reward(
            self.config, eligible=100, completed=20, **common
        )
        self.assertGreater(better.reward, stranded.reward)
        self.assertGreater(stranded.terminal_unfinished_cost, better.terminal_unfinished_cost)

    def test_tracker_accumulates_and_enforces_episode_monotonicity(self):
        tracker = TrafficOutcomeReward(self.config)
        first = tracker.step(
            eligible=20, completed=5, queue=2, spillback=0, starvation=0
        )
        final = tracker.step(
            eligible=30, completed=20, queue=1, spillback=0, starvation=0, terminal=True
        )
        summary = tracker.summary()
        self.assertEqual(summary["steps"], 2)
        self.assertAlmostEqual(summary["total_reward"], first.reward + final.reward)
        self.assertTrue(summary["terminal_seen"])
        with self.assertRaisesRegex(RuntimeError, "reset"):
            tracker.step(eligible=30, completed=20, queue=0, spillback=0, starvation=0)
        tracker.reset()
        tracker.step(eligible=10, completed=4, queue=0, spillback=0, starvation=0)
        with self.assertRaisesRegex(ValueError, "cannot decrease"):
            tracker.step(eligible=9, completed=4, queue=0, spillback=0, starvation=0)

    def test_invalid_counts_and_nonfixed_scales_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            TrafficRewardConfig(0, 1, 1, 1)
        with self.assertRaisesRegex(ValueError, "exceed"):
            traffic_outcome_reward(
                self.config, eligible=5, completed=6,
                queue=0, spillback=0, starvation=0,
            )
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            traffic_outcome_reward(
                self.config, eligible=5, completed=4,
                queue=-1, spillback=0, starvation=0,
            )

    def test_reward_configuration_is_immutable_and_normalized_to_floats(self):
        config = TrafficRewardConfig(100, 20, 2, 4)
        self.assertIsInstance(config.eligible_demand_normalizer, float)
        with self.assertRaises((AttributeError, TypeError)):
            config.queue_normalizer = 99


if __name__ == "__main__":
    unittest.main()
