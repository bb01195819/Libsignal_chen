# Xuancheng Lane-Max Reward DQN generalization comparison

Both sides use `dqn_lane_max_reward`; the intended model difference is the
training-flow regime. `single-flow` was trained on one Xuancheng 4/3 00:00
flow, while `multiflow` rotated through the 24 hourly Xuancheng 4/3 flows.

For every row pair below, the two models were evaluated on exactly the same
road network and flow. Values are mean +/- sample standard deviation over
simulator seeds 0, 1, and 2. Episode-200 checkpoints were loaded in evaluation
mode without training or parameter updates.

| Test flow | Traffic demand | Model | Travel time (s) ↓ | Queue ↓ | Delay ↓ | Throughput ↑ | Legacy throughput | Completion ↑ | Mean reward ↑ |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 4/3 00:00 | 2,694 (medium/reference) | Single-flow | **247.13 +/- 0.61** | **0.0303 +/- 0.0030** | **0.0065 +/- 0.0004** | **2556.3 +/- 2.1** | 2682.7 +/- 0.6 | **94.89 +/- 0.08%** | **-5.55 +/- 0.70** |
| 4/3 00:00 | 2,694 (medium/reference) | Multiflow | 287.02 +/- 18.79 | 0.2755 +/- 0.1138 | 0.0255 +/- 0.0060 | 2514.7 +/- 24.2 | 2667.3 +/- 13.3 | 93.34 +/- 0.90% | -49.90 +/- 24.40 |
| 4/6 03:00 | 981 (low) | Single-flow | **299.48 +/- 6.14** | **0.0670 +/- 0.0163** | **0.0059 +/- 0.0010** | **888.3 +/- 2.3** | 972.3 +/- 2.1 | **90.55 +/- 0.24%** | **-12.20 +/- 0.61** |
| 4/6 03:00 | 981 (low) | Multiflow | 348.45 +/- 26.01 | 0.1854 +/- 0.0623 | 0.0179 +/- 0.0034 | 876.0 +/- 9.5 | 971.3 +/- 0.6 | 89.30 +/- 0.97% | -29.92 +/- 10.82 |
| 4/5 05:00 | 2,947 (medium) | Single-flow | 356.09 +/- 17.73 | 0.6614 +/- 0.1796 | 0.0313 +/- 0.0020 | 2327.7 +/- 34.3 | 2802.3 +/- 20.3 | 78.98 +/- 1.16% | -114.44 +/- 40.90 |
| 4/5 05:00 | 2,947 (medium) | Multiflow | **296.79 +/- 8.69** | **0.2563 +/- 0.0582** | **0.0286 +/- 0.0043** | **2552.7 +/- 8.6** | 2895.3 +/- 1.5 | **86.62 +/- 0.29%** | **-46.44 +/- 10.54** |
| 4/7 10:00 | 16,890 (high) | Single-flow | 984.87 +/- 72.24 | 16.9259 +/- 1.2408 | 0.2248 +/- 0.0083 | 6752.0 +/- 749.7 | 13357.0 +/- 385.6 | 39.98 +/- 4.44% | -3130.99 +/- 268.97 |
| 4/7 10:00 | 16,890 (high) | Multiflow | **367.12 +/- 29.39** | **2.6769 +/- 0.6041** | **0.1079 +/- 0.0006** | **14501.7 +/- 526.4** | 16518.3 +/- 50.2 | **85.86 +/- 3.12%** | **-467.32 +/- 129.58** |

`Throughput` is the corrected count of completed vehicles. `Legacy throughput`
is retained only for comparison with older LibSignal outputs and must not be
interpreted as completed vehicles. Completion is recomputed as corrected
throughput divided by eligible demand at the final simulation tick.

The low/medium/high labels are relative labels for these four selected test
flows. The vehicle count is the authoritative traffic-demand value.

The multiflow model is slightly worse on the reference and unseen low-demand
flows, but it is consistently better across all reported metrics on the unseen
medium- and high-demand flows. The high-demand case shows the largest
generalization gain: completion rises from 39.98% to 85.86%, while travel time
falls from 984.87 s to 367.12 s.
