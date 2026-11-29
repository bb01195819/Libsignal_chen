# Xuancheng Lane-Max PPO vs Flat Lane-Max DQN

Replicated comparison runs: **18/18**; built-in PPO training runs added: **4**.

For each flow, all three models were trained on that same signal-legal-v2 flow. Training-seed-0 episode-200 checkpoints are evaluated with simulator seeds 0, 1, and 2.

| Test/training flow | Demand | Model | Episodes | N | Travel time (s) | Queue | Delay | Throughput | Completion | Mean reward |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4/3 20:00 | 12,797 | Flat Lane-Max DQN (no communication) | 200 | 3 | 321.99 +/- 1.88 | 1.3184 +/- 0.0173 | 0.0586 +/- 0.0003 | 11280.7 +/- 33.1 | 88.15 +/- 0.26% | -300.99 +/- 2.60 |
| 4/3 20:00 | 12,797 | Flat Lane-Max DQN (+ neighbor communication) | 200 | 3 | 268.21 +/- 0.36 | 0.5426 +/- 0.0096 | 0.0550 +/- 0.0009 | 11971.0 +/- 4.0 | 93.55 +/- 0.04% | -98.01 +/- 2.16 |
| 4/3 20:00 | 12,797 | Lane-Max PPO | 200 | 3 | 389.96 +/- 9.69 | 2.4069 +/- 0.1910 | 0.0658 +/- 0.0030 | 10602.0 +/- 109.3 | 82.85 +/- 0.85% | -559.20 +/- 79.02 |
| 4/3 20:00 | 12,797 | Built-in PPO (seed 0) | 200 | 1 | 398.90 | 2.4826 | 0.0665 | 10,488 | 81.96% | -608.13 |
| 4/3 20:00 | 12,797 | Built-in PPO (seed 1) | 2,000 | 1 | 391.16 | 2.3062 | 0.0587 | 10,633 | 83.09% | -515.13 |
| 4/3 07:00 | 35,284 | Flat Lane-Max DQN (no communication) | 200 | 3 | 907.05 +/- 13.19 | 20.1473 +/- 0.5750 | 0.2674 +/- 0.0040 | 14172.3 +/- 454.3 | 40.17 +/- 1.29% | -3940.50 +/- 90.20 |
| 4/3 07:00 | 35,284 | Flat Lane-Max DQN (+ neighbor communication) | 200 | 3 | 923.87 +/- 3.70 | 20.3100 +/- 0.0978 | 0.2687 +/- 0.0027 | 13747.0 +/- 110.5 | 38.96 +/- 0.31% | -4095.82 +/- 55.52 |
| 4/3 07:00 | 35,284 | Lane-Max PPO | 200 | 3 | 1155.19 +/- 3.30 | 31.2523 +/- 0.3859 | 0.3420 +/- 0.0043 | 9078.7 +/- 112.7 | 25.73 +/- 0.32% | -6011.71 +/- 28.21 |
| 4/3 07:00 | 35,284 | Built-in PPO (seed 0) | 200 | 1 | 1,175.26 | 29.3878 | 0.3314 | 8,746 | 24.79% | -5,255.12 |
| 4/3 07:00 | 35,284 | Built-in PPO (seed 1) | 2,000 | 1 | 988.96 | 21.3413 | 0.2627 | 12,506 | 35.44% | -3,689.79 |

Throughput is the corrected completed-trip count. Completion is corrected throughput divided by eligible demand at the terminal simulation tick.

All three models use the Lane-Max spillback reward family, but PPO and DQN have different optimization dynamics; traffic metrics remain the primary comparison.

The built-in PPO rows use the default PPO reward/configuration rather than the
Lane-Max PPO ablation. Their values are the final evaluation reported by each
training run on its own training flow (`N=1`); the other rows are means +/-
sample SD across simulator seeds 0, 1, and 2. The 200-episode built-in runs
used training seed 0; the 2,000-episode runs used training seed 1. Therefore,
the episode-count contrast is descriptive, not a controlled estimate of
training duration alone. A multi-seed evaluation with matched training and
simulator seeds is needed for a direct statistical comparison. Source logs:
[`200ep h20`](../../data/output_data/tsc/batch/xuancheng_ppo_0403h20_seed0_200ep.log),
[`200ep h07`](../../data/output_data/tsc/batch/xuancheng_ppo_0403h07_seed0_200ep.log),
[`2000ep h20`](../../data/output_data/tsc/batch/xuancheng_ppo_builtin_h20_seed1_2000ep.log), and
[`2000ep h07`](../../data/output_data/tsc/batch/xuancheng_ppo_builtin_h07_seed1_2000ep.log).
