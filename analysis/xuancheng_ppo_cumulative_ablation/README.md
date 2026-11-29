# Xuancheng cumulative PPO ablation results

All runs use one training seed (model seed 42, simulator seed 0), 200 episodes,
and the same signal-legal-v2 road network. Each stage includes every earlier change.

| Stage | Flow | Travel time (s) | Queue | Delay | Throughput | Completion | Reward |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1: lane-max reward | h07 | 1156.41 | 31.6043 | 0.3430 | 9049 | 25.65% | -6083.21 |
| 1: lane-max reward | h20 | 381.44 | 2.2407 | 0.0634 | 10721 | 83.78% | -485.83 |
| 1+2: lane-max + capacity normalization | h07 | 1286.29 | 37.4485 | 0.3882 | 6571 | 18.62% | -7200.59 |
| 1+2: lane-max + capacity normalization | h20 | 522.71 | 6.2259 | 0.1379 | 9645 | 75.37% | -1363.76 |
| 1+2+3: lane-max + normalization + ReLU | h07 | 1291.64 | 37.7219 | 0.3955 | 6519 | 18.48% | -7202.55 |
| 1+2+3: lane-max + normalization + ReLU | h20 | 660.26 | 9.1615 | 0.1695 | 8665 | 67.71% | -1823.95 |
| 1+2+3+4: previous + tuned PPO | h07 | 1473.71 | 46.5028 | 0.4571 | 2852 | 8.08% | -8652.54 |
| 1+2+3+4: previous + tuned PPO | h20 | 1223.25 | 19.2018 | 0.2744 | 4077 | 31.86% | -3860.53 |

Reward is only directly comparable within experiments sharing a reward definition.
Traffic metrics should remain the primary comparison.
