# Xuancheng h20 Flat Lane-Max DQN: no communication vs neighbor communication

Completed runs: **36/36**.

Both models were trained on the same 4/3 h20 signal-legal flow. Each cell uses the seed-0 checkpoint evaluated with simulator seeds 0, 1, and 2.

| Test flow | Demand | Model | N | Travel time (s) | Queue | Delay | Throughput | Completion | Mean reward |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 4/3 20:00 (training flow) | 12,797 | Flat Lane-Max DQN h20 (no communication) | 3 | 321.99 +/- 1.88 | 1.3184 +/- 0.0173 | 0.0586 +/- 0.0003 | 11280.7 +/- 33.1 | 88.15 +/- 0.26% | -300.99 +/- 2.60 |
| 4/3 20:00 (training flow) | 12,797 | Flat Lane-Max DQN h20 (+ neighbor communication) | 3 | 268.21 +/- 0.36 | 0.5426 +/- 0.0096 | 0.0550 +/- 0.0009 | 11971.0 +/- 4.0 | 93.55 +/- 0.04% | -98.01 +/- 2.16 |
| 4/3 00:00 | 2,694 | Flat Lane-Max DQN h20 (no communication) | 3 | 271.79 +/- 11.29 | 0.1891 +/- 0.0783 | 0.0179 +/- 0.0007 | 2531.7 +/- 18.9 | 93.97 +/- 0.70% | -35.39 +/- 13.11 |
| 4/3 00:00 | 2,694 | Flat Lane-Max DQN h20 (+ neighbor communication) | 3 | 287.47 +/- 1.22 | 0.2963 +/- 0.0072 | 0.0202 +/- 0.0001 | 2504.0 +/- 4.4 | 92.95 +/- 0.16% | -55.23 +/- 4.29 |
| 4/6 03:00 | 981 | Flat Lane-Max DQN h20 (no communication) | 3 | 308.12 +/- 0.45 | 0.0865 +/- 0.0006 | 0.0106 +/- 0.0001 | 890.3 +/- 1.5 | 90.76 +/- 0.16% | -16.22 +/- 0.14 |
| 4/6 03:00 | 981 | Flat Lane-Max DQN h20 (+ neighbor communication) | 3 | 320.06 +/- 1.20 | 0.1166 +/- 0.0024 | 0.0144 +/- 0.0001 | 889.0 +/- 1.0 | 90.62 +/- 0.10% | -22.01 +/- 0.09 |
| 4/5 05:00 | 2,947 | Flat Lane-Max DQN h20 (no communication) | 3 | 299.66 +/- 0.50 | 0.3031 +/- 0.0032 | 0.0232 +/- 0.0002 | 2496.7 +/- 1.5 | 84.72 +/- 0.05% | -60.17 +/- 0.43 |
| 4/5 05:00 | 2,947 | Flat Lane-Max DQN h20 (+ neighbor communication) | 3 | 301.33 +/- 0.53 | 0.3169 +/- 0.0029 | 0.0213 +/- 0.0002 | 2484.0 +/- 2.0 | 84.29 +/- 0.07% | -60.13 +/- 0.33 |
| 4/7 10:00 | 16,890 | Flat Lane-Max DQN h20 (no communication) | 3 | 425.54 +/- 8.21 | 4.8040 +/- 0.1084 | 0.1088 +/- 0.0016 | 13495.0 +/- 94.2 | 79.90 +/- 0.56% | -946.15 +/- 41.09 |
| 4/7 10:00 | 16,890 | Flat Lane-Max DQN h20 (+ neighbor communication) | 3 | 393.09 +/- 0.24 | 4.4700 +/- 0.1117 | 0.1100 +/- 0.0006 | 14171.3 +/- 85.4 | 83.91 +/- 0.51% | -830.75 +/- 28.96 |
| 4/4 07:00 (unseen) | 35,059 | Flat Lane-Max DQN h20 (no communication) | 3 | 975.17 +/- 14.02 | 26.3305 +/- 0.4234 | 0.3079 +/- 0.0066 | 11405.0 +/- 277.3 | 32.53 +/- 0.79% | -5122.82 +/- 70.45 |
| 4/4 07:00 (unseen) | 35,059 | Flat Lane-Max DQN h20 (+ neighbor communication) | 3 | 970.50 +/- 15.12 | 27.0376 +/- 0.6764 | 0.3070 +/- 0.0048 | 11298.0 +/- 304.1 | 32.23 +/- 0.87% | -4936.32 +/- 145.02 |

Throughput is the corrected completed-trip count. Completion is completed vehicles divided by eligible demand at the terminal simulation tick.
