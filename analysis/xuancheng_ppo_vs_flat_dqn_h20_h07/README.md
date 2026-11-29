# Xuancheng PPO vs Flat Lane-Max DQN on matched h20 and h07 flows

Completed runs: **18/18**.

For each flow, all three models were trained on that same flow. The training-seed-0 episode-200 checkpoint is evaluated with simulator seeds 0, 1, and 2.

| Test/training flow | Demand | Model | N | Travel time (s) | Queue | Delay | Throughput | Completion | Mean reward |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 4/3 20:00 | 12,797 | Flat Lane-Max DQN (no communication) | 3 | 321.99 +/- 1.88 | 1.3184 +/- 0.0173 | 0.0586 +/- 0.0003 | 11280.7 +/- 33.1 | 88.15 +/- 0.26% | -300.99 +/- 2.60 |
| 4/3 20:00 | 12,797 | Flat Lane-Max DQN (+ neighbor communication) | 3 | 268.21 +/- 0.36 | 0.5426 +/- 0.0096 | 0.0550 +/- 0.0009 | 11971.0 +/- 4.0 | 93.55 +/- 0.04% | -98.01 +/- 2.16 |
| 4/3 20:00 | 12,797 | PPO | 3 | 414.75 +/- 4.63 | 2.6885 +/- 0.0809 | 0.0685 +/- 0.0008 | 10359.7 +/- 51.2 | 80.95 +/- 0.40% | -662.83 +/- 29.50 |
| 4/3 07:00 | 35,284 | Flat Lane-Max DQN (no communication) | 3 | 907.05 +/- 13.19 | 20.1473 +/- 0.5750 | 0.2674 +/- 0.0040 | 14172.3 +/- 454.3 | 40.17 +/- 1.29% | -3940.50 +/- 90.20 |
| 4/3 07:00 | 35,284 | Flat Lane-Max DQN (+ neighbor communication) | 3 | 923.87 +/- 3.70 | 20.3100 +/- 0.0978 | 0.2687 +/- 0.0027 | 13747.0 +/- 110.5 | 38.96 +/- 0.31% | -4095.82 +/- 55.52 |
| 4/3 07:00 | 35,284 | PPO | 3 | 1173.50 +/- 4.14 | 29.4308 +/- 0.2360 | 0.3280 +/- 0.0010 | 8904.7 +/- 104.2 | 25.24 +/- 0.30% | -5264.32 +/- 17.41 |

Throughput is the corrected completed-trip count. Completion is corrected throughput divided by eligible demand at the terminal simulation tick.

Mean reward is environment-dependent policy reward and is shown for diagnostics; the traffic metrics are the primary cross-algorithm comparison because PPO and Lane-Max DQN optimize different reward definitions.
