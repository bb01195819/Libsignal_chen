# Xuancheng matched graph-DQN comparison

Completed runs: **27/27**. Each cell uses CityFlow simulator seeds 0, 1 and 2.

| Test flow | Demand | Model | Training flow | N | Travel time (s) | Queue | Delay | Corrected throughput | Completion | Mean reward |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 4/6 03:00 | 981 | Matched graph-DQN seed 0 | 4/3 h20 | 3 | 751.23 ± 1.63 | 1.1422 ± 0.0036 | 0.0540 ± 0.0003 | 622.7 ± 4.0 | 63.47 ± 0.41% | -191.65 ± 3.21 |
| 4/6 03:00 | 981 | Flat lane-max DQN seed 0 | 4/3 h20 | 3 | 308.12 ± 0.45 | 0.0865 ± 0.0006 | 0.0106 ± 0.0001 | 890.3 ± 1.5 | 90.76 ± 0.16% | -16.22 ± 0.14 |
| 4/6 03:00 | 981 | Multi-flow lane-max DQN seed 0 | 4/3 h00-h23 | 3 | 328.54 ± 1.83 | 0.1392 ± 0.0047 | 0.0151 ± 0.0007 | 881.7 ± 4.2 | 89.87 ± 0.42% | -21.52 ± 1.14 |
| 4/7 10:00 | 16,890 | Matched graph-DQN seed 0 | 4/3 h20 | 3 | 1245.04 ± 10.42 | 21.6808 ± 0.3408 | 0.2737 ± 0.0027 | 4412.3 ± 133.4 | 26.13 ± 0.79% | -4029.23 ± 56.67 |
| 4/7 10:00 | 16,890 | Flat lane-max DQN seed 0 | 4/3 h20 | 3 | 425.54 ± 8.21 | 4.8040 ± 0.1084 | 0.1088 ± 0.0016 | 13495.0 ± 94.2 | 79.90 ± 0.56% | -946.15 ± 41.09 |
| 4/7 10:00 | 16,890 | Multi-flow lane-max DQN seed 0 | 4/3 h00-h23 | 3 | 390.33 ± 7.76 | 3.1396 ± 0.1442 | 0.1080 ± 0.0012 | 14124.7 ± 200.9 | 83.63 ± 1.19% | -572.35 ± 41.13 |
| 4/4 07:00 | 35,059 | Matched graph-DQN seed 0 | 4/3 h20 | 3 | 1321.76 ± 3.61 | 39.7309 ± 0.1579 | 0.3752 ± 0.0020 | 5018.0 ± 61.7 | 14.32 ± 0.18% | -7711.10 ± 29.73 |
| 4/4 07:00 | 35,059 | Flat lane-max DQN seed 0 | 4/3 h20 | 3 | 975.17 ± 14.02 | 26.3305 ± 0.4234 | 0.3079 ± 0.0066 | 11405.0 ± 277.3 | 32.53 ± 0.79% | -5122.82 ± 70.45 |
| 4/4 07:00 | 35,059 | Multi-flow lane-max DQN seed 0 | 4/3 h00-h23 | 3 | 922.60 ± 15.49 | 23.0370 ± 0.5971 | 0.2795 ± 0.0038 | 13056.7 ± 305.9 | 37.24 ± 0.87% | -4580.26 ± 76.69 |

Matched graph and flat models were both trained on 4/3 h20 with model seed 42. Multi-flow was trained across 4/3 h00-h23. All reported throughput values are corrected completed-trip counts; `±` is sample SD across simulator seeds.
