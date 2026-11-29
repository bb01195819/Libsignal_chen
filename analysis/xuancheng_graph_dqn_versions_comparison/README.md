# Graph Lane-Max DQN versions vs original flat Lane-Max DQN

Complete model-flow cells: **25/25**; evaluations: **75/75**.

Each model uses its training-seed-0 episode-200 checkpoint. All models were trained on 4/3 h20 and evaluated on the same five signal-legal-v2 flows with simulator seeds 0, 1 and 2. Values are mean ± sample SD.

| Test flow | Demand | Model | N | Travel time (s) ↓ | Queue ↓ | Delay ↓ | Throughput ↑ | Completion ↑ | Mean reward ↑ | Δ completion vs flat |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4/3 00:00 | 2,694 | Original flat Lane-Max DQN (h20) | 3 | 271.79 ± 11.29 | 0.1891 ± 0.0783 | 0.0179 ± 0.0007 | 2531.7 ± 18.9 | 93.97 ± 0.70% | -35.39 ± 13.11 | +0.00 pp |
| 4/3 00:00 | 2,694 | Graph Lane-Max DQN (base) | 3 | 453.68 ± 6.40 | 1.3721 ± 0.0378 | 0.0443 ± 0.0013 | 2277.7 ± 21.9 | 84.55 ± 0.82% | -386.92 ± 8.39 | -9.43 pp |
| 4/3 00:00 | 2,694 | Graph Lane-Max DQN (Equivariant v2) | 3 | 1178.17 ± 2.19 | 5.8104 ± 0.0256 | 0.1198 ± 0.0019 | 1317.3 ± 10.1 | 48.90 ± 0.38% | -1075.66 ± 9.01 | -45.08 pp |
| 4/3 00:00 | 2,694 | Graph Lane-Max DQN (Phase-Equivariant) | 3 | 527.46 ± 9.56 | 1.6618 ± 0.0341 | 0.0537 ± 0.0003 | 2154.0 ± 16.5 | 79.96 ± 0.61% | -469.83 ± 9.74 | -14.02 pp |
| 4/3 00:00 | 2,694 | Graph Lane-Max DQN (Equivariant v3) | 3 | 252.04 ± 0.31 | 0.0614 ± 0.0025 | 0.0103 ± 0.0003 | 2555.3 ± 0.6 | 94.85 ± 0.02% | -12.46 ± 0.47 | +0.88 pp |
| 4/6 03:00 | 981 | Original flat Lane-Max DQN (h20) | 3 | 308.12 ± 0.45 | 0.0865 ± 0.0006 | 0.0106 ± 0.0001 | 890.3 ± 1.5 | 90.76 ± 0.16% | -16.22 ± 0.14 | +0.00 pp |
| 4/6 03:00 | 981 | Graph Lane-Max DQN (base) | 3 | 395.68 ± 1.77 | 0.3122 ± 0.0044 | 0.0202 ± 0.0009 | 824.7 ± 3.1 | 84.06 ± 0.31% | -65.37 ± 1.05 | -6.69 pp |
| 4/6 03:00 | 981 | Graph Lane-Max DQN (Equivariant v2) | 3 | 969.71 ± 7.36 | 1.7684 ± 0.0215 | 0.0705 ± 0.0023 | 464.3 ± 4.0 | 47.33 ± 0.41% | -311.41 ± 2.11 | -43.42 pp |
| 4/6 03:00 | 981 | Graph Lane-Max DQN (Phase-Equivariant) | 3 | 448.70 ± 1.54 | 0.4588 ± 0.0020 | 0.0273 ± 0.0002 | 798.3 ± 1.5 | 81.38 ± 0.16% | -118.42 ± 0.06 | -9.38 pp |
| 4/6 03:00 | 981 | Graph Lane-Max DQN (Equivariant v3) | 3 | 284.84 ± 0.34 | 0.0342 ± 0.0010 | 0.0048 ± 0.0002 | 895.3 ± 2.3 | 91.27 ± 0.24% | -5.70 ± 0.16 | +0.51 pp |
| 4/5 05:00 | 2,947 | Original flat Lane-Max DQN (h20) | 3 | 299.66 ± 0.50 | 0.3031 ± 0.0032 | 0.0232 ± 0.0002 | 2496.7 ± 1.5 | 84.72 ± 0.05% | -60.17 ± 0.43 | +0.00 pp |
| 4/5 05:00 | 2,947 | Graph Lane-Max DQN (base) | 3 | 362.69 ± 6.89 | 0.7836 ± 0.0602 | 0.0374 ± 0.0012 | 2356.0 ± 46.0 | 79.95 ± 1.56% | -155.44 ± 13.25 | -4.77 pp |
| 4/5 05:00 | 2,947 | Graph Lane-Max DQN (Equivariant v2) | 3 | 827.79 ± 1.55 | 4.2738 ± 0.0144 | 0.1093 ± 0.0025 | 1386.3 ± 3.5 | 47.04 ± 0.12% | -741.18 ± 3.16 | -37.67 pp |
| 4/5 05:00 | 2,947 | Graph Lane-Max DQN (Phase-Equivariant) | 3 | 434.88 ± 0.61 | 1.2098 ± 0.0069 | 0.0470 ± 0.0004 | 2203.3 ± 0.6 | 74.76 ± 0.02% | -323.12 ± 0.48 | -9.95 pp |
| 4/5 05:00 | 2,947 | Graph Lane-Max DQN (Equivariant v3) | 3 | 273.03 ± 0.84 | 0.0933 ± 0.0096 | 0.0144 ± 0.0003 | 2574.3 ± 12.5 | 87.36 ± 0.42% | -20.57 ± 1.59 | +2.64 pp |
| 4/7 10:00 | 16,890 | Original flat Lane-Max DQN (h20) | 3 | 425.54 ± 8.21 | 4.8040 ± 0.1084 | 0.1088 ± 0.0016 | 13495.0 ± 94.2 | 79.90 ± 0.56% | -946.15 ± 41.09 | +0.00 pp |
| 4/7 10:00 | 16,890 | Graph Lane-Max DQN (base) | 3 | 822.74 ± 1.54 | 14.4345 ± 0.2210 | 0.1946 ± 0.0018 | 8398.0 ± 192.6 | 49.72 ± 1.14% | -2933.12 ± 80.07 | -30.18 pp |
| 4/7 10:00 | 16,890 | Graph Lane-Max DQN (Equivariant v2) | 3 | 1122.05 ± 4.94 | 20.9575 ± 0.3576 | 0.2068 ± 0.0022 | 6138.3 ± 60.4 | 36.34 ± 0.35% | -3675.84 ± 56.17 | -43.55 pp |
| 4/7 10:00 | 16,890 | Graph Lane-Max DQN (Phase-Equivariant) | 3 | 703.45 ± 15.87 | 10.5138 ± 0.4210 | 0.1568 ± 0.0015 | 10176.0 ± 183.7 | 60.25 ± 1.08% | -2372.15 ± 64.77 | -19.65 pp |
| 4/7 10:00 | 16,890 | Graph Lane-Max DQN (Equivariant v3) | 3 | 310.94 ± 1.52 | 1.2755 ± 0.0500 | 0.0867 ± 0.0001 | 15309.3 ± 16.9 | 90.64 ± 0.10% | -241.57 ± 5.59 | +10.75 pp |
| 4/4 07:00 (unseen) | 35,059 | Original flat Lane-Max DQN (h20) | 3 | 975.17 ± 14.02 | 26.3305 ± 0.4234 | 0.3079 ± 0.0066 | 11405.0 ± 277.3 | 32.53 ± 0.79% | -5122.82 ± 70.45 | +0.00 pp |
| 4/4 07:00 (unseen) | 35,059 | Graph Lane-Max DQN (base) | 3 | 1258.44 ± 10.75 | 40.1842 ± 0.6738 | 0.3630 ± 0.0039 | 5886.0 ± 217.3 | 16.79 ± 0.62% | -7895.19 ± 102.40 | -15.75 pp |
| 4/4 07:00 (unseen) | 35,059 | Graph Lane-Max DQN (Equivariant v2) | 3 | 1225.10 ± 2.79 | 37.7698 ± 0.5367 | 0.3223 ± 0.0033 | 7431.3 ± 68.5 | 21.20 ± 0.20% | -7064.17 ± 111.83 | -11.33 pp |
| 4/4 07:00 (unseen) | 35,059 | Graph Lane-Max DQN (Phase-Equivariant) | 3 | 1064.45 ± 3.82 | 31.6923 ± 0.6025 | 0.3192 ± 0.0013 | 9915.0 ± 73.7 | 28.28 ± 0.21% | -6692.97 ± 81.71 | -4.25 pp |
| 4/4 07:00 (unseen) | 35,059 | Graph Lane-Max DQN (Equivariant v3) | 3 | 886.32 ± 7.03 | 24.2544 ± 0.6627 | 0.2898 ± 0.0017 | 13325.7 ± 145.8 | 38.01 ± 0.42% | -5060.43 ± 137.13 | +5.48 pp |

Throughput is the corrected completed-trip count. Completion is completed demand divided by eligible demand at the terminal simulation tick. `Mean reward` is reported for context; traffic outcome metrics are the primary comparison.
