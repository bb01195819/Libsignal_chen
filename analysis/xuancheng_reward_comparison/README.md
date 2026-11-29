# Xuancheng reward-variant metric comparison

This comparison uses the **final line** of each completed 200-episode CityFlow
run's `BRF.log`; it does not average intermediate validation episodes. The
machine-readable values and source paths are in [metrics.csv](metrics.csv).

## Completed runs — provisional combined comparison

The completed 200-episode runs are placed in one table for an initial
comparison. Changes are relative to the original DQN v2: lower travel time,
queue, and delay are better; higher throughput and completion are better.

| Run | Added mechanism(s) | Travel time (s) | vs. original | Queue | vs. original | Delay | vs. original | Throughput | vs. original | Completion |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original `DQN v2` | Local incoming-lane waiting-count reward only | 358.0869 | — | 0.2380 | — | 0.0175 | — | **2669** | — | not logged |
| `DQNSpillback` | Road-average, geometry-normalized saturation-duration penalty | 289.7034 | -19.10% | 0.3387 | +42.31% | 0.0105 | -40.00% | 2492 | -6.63% | 92.50% (2492/2694) |
| `DQNSpillbackGuard` (old) | Worst-single-lane penalty, expanded observation, 120-s service guard, 10-s minimum green | 258.5271 | -27.80% | **0.0937** | -60.63% | 0.0119 | -32.00% | 2554 | -4.31% | **94.80%** (2554/2694) |
| `DQNSpillbackGuard` / lane-max (current) | Same bundle on original roadnet and signal-legal flow | **258.0954** | **-27.92%** | 0.0949 | -60.13% | **0.0115** | -34.29% | 2552 | -4.38% | 94.73% (2552/2694) |
| `DQNLaneMaxReward` | Worst-incoming-lane saturation-duration reward only; no expanded observation or action guard | **247.2549 ± 0.4904** | **-30.95%** | **0.0308 ± 0.0028** | **-87.06%** | **0.0062 ± 0.0002** | **-64.57%** | **2556.2 ± 1.1** | -4.23% | **94.89 ± 0.04%** (5 seeds) |

`throughput` and `completion` are related but not interchangeable in these
logs. Completion is the reliable percentage where it is available:
`completed / 2694`.

## Preliminary reading

The two guard-bundle versions are effectively tied: the current lane-max run
is 0.4317 seconds lower in travel time, while the earlier guard run has 0.07
percentage points higher completion. Those differences are far too small for a
single-seed conclusion. The separate `DQNLaneMaxReward` ablation has now
completed seeds 0–4 and is the strongest result in this table: 247.2549 ±
0.4904 seconds travel time and 94.89 ± 0.04% completion. Compared with the
original DQN v2, it has about 31% lower travel time and 88% lower reported
queue, while throughput is about 4% lower. Mean reward is deliberately
excluded from cross-version ranking because the added penalty changes its
numerical scale.

The values above are useful as a combined preliminary comparison. They are not
a causal ablation because the demand files, and for the old guard run also the
roadnet/action-space history, differ between runs.

## What each mechanism changes

| Version | Mechanism scope |
| --- | --- |
| Original DQN | Reward is `12 *` the local incoming-lane waiting-count generator (negative waiting signal); there is no direct spillback or anti-starvation term. |
| Road-average spillback | Adds a penalty after an incoming **road's average** occupancy stays over 85% for 30 seconds. Empty sibling lanes can dilute a congested turning lane. |
| Guard bundle | Replaces that average with the worst direct incoming lane; adds occupancy, saturation duration, per-movement queued-red time and current-green time to observation; additionally overrides an action to serve a legally green queued movement after 120 seconds, with 10 seconds minimum green. |
| Current lane-max run | The same bundle, but on the restored original roadnet and the signal-legal flow. Short-feeder information is observation-only, not part of reward. |
| Lane-max reward ablation | Keeps only the local worst-incoming-lane saturation-duration penalty. It has no expanded congestion observation, no short-feeder feature, and no action override. |

## Implemented but not trained: no metric yet

The following isolated variants are code-complete and tested, but have **no
completed training run**, so they are intentionally absent from `metrics.csv`:

| Agent | Single hypothesis |
| --- | --- |
| `dqn_lane_occupancy_reward` | Per-lane geometry-normalized saturation penalty |
| `dqn_lane_queue_reward` | Persistent per-lane `>=10` waiting-vehicle penalty |
| `dqn_upstream_queue_reward` | Persistent queue penalty on short feeder approaches |
| `dqn_congestion_observation` | Congestion features in observation only |
| `dqn_max_red_guard` | Route-aware maximum-red service action guard |
| `dqn_queue_clear_guard` | Bounded clearance attempt for a persistent queue |
| `dqn_downstream_guard` | Avoid discharging into a full receiving lane when a safe demanded phase exists |

## Fair next comparison

The missing control is a fresh, plain `DQNAgent` training run using exactly
`roadnet_xuancheng250319.json`,
`flow_2023_04_03_first_hour_cityflow_signal_legal.json`, 200 episodes, seed 0,
and the same final greedy 3,600-step evaluation. Once that control exists,
compare it against `lane_max_signal_legal`; only then can changes in travel
time, queue, delay, and completion be attributed to the reward/guard bundle.

For a mechanism-by-mechanism result, train each seven isolated variants under
those same conditions and report multiple seeds, rather than interpreting the
single-seed historical rows as an ablation study.
