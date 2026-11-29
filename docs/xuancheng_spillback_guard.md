# Xuancheng DQN lane-max spillback guard experiment (2026-10-03)

The current run uses the original `roadnet_xuancheng250319.json` and the
signal-legal `flow_2023_04_03_first_hour_cityflow_signal_legal.json`
(2023-04-03 00:00–01:00, 2,694 flow records), with seed 0. It starts a fresh
200-episode CityFlow DQN with validation after every episode. Validation uses
the same flow; it is not a held-out generalization test.

## Why reward alone was insufficient

The old reward averaged occupancy across all lanes of each incoming road. A
full turning lane could be hidden by empty adjacent lanes. Waiting vehicles
beyond those incoming roads were outside the reward, and there was no demand
service deadline.

Three roadLinks remain red in every source phase:

| Intersection | RoadLink | From | To |
| --- | --- | --- | --- |
| 34180200000236 | 10 | 34180200732 | 34180200724 |
| 34180200000236 | 11 | 34180200732 | 34180200728 |
| 34180200006777 | 7 | 34180204340 | 34180202076_1 |

The source SUMO signal program keeps the three movements red in every phase,
and the original valid flow uses none of them. They are therefore treated as
forbidden. Earlier repaired-roadnet runs and their checkpoints are historical
output only. The active experiment restores the original CityFlow phase layout;
LibSignal continues to reserve source phase 0 as its transition phase.

`repair_cityflow_routes.py --require-signal-green` excludes permanently red
roadLinks while reconstructing routes. The corrected flow is
`flow_2023_04_03_first_hour_cityflow_signal_legal.json`: all 2,694 trips remain,
2,124 routes change, and none uses a forbidden movement.

## Controller behavior

The registered agent is `dqn_spillback_guard`. Original DQN and
`dqn_spillback` checkpoints remain separate; the new state/action dimensions
require training from scratch.

- Base local queue reward plus a per-lane saturation-duration penalty. Capacity
  is estimated using road polyline length minus nonvirtual junction widths and
  7.5 m vehicle spacing. Saturation starts at 85%, releases below 70%, and the
  penalty grows after 30 seconds with weight 12. The worst direct incoming lane
  is used instead of an average, and the final added penalty is capped at 10.
- One-hop feeder lanes of short approaches are observation context only. They
  do not enter the reward and use the same 120-second service threshold.
- State additionally contains per-lane occupancy, saturation duration,
  per-movement queued red duration and current green duration.
- A queued movement reaching 120 seconds without green triggers oldest-first
  service using an existing valid phase. Start-lane queues indicate potential
  demand for each turn; this deliberately does not infer individual routes.
- Minimum actual green is 10 seconds; the existing World applies source phase
  0 as a 5-second transition. The 120 seconds is an intervention threshold, not a strict
  bound: 10-second decisions, clearance and simultaneous overdue movements can
  extend it. This prevents indefinite policy starvation, not physical blockage
  by a full downstream road.
- The guard applies to random warm-up, exploration and evaluation. Returned
  guarded actions are the actions stored by the normal trainer.

This is a DQN plus a local service guard on the original CityFlow roadnet, not
a reward-only ablation. Repaired-roadnet results used a different action space
and are not directly comparable.

## Replay and diagnostics

`world.replay_final_only: true` disables replay during training and intermediate
validation. After checkpoint 200 is saved, the trainer reloads it and records
one 3,600-step greedy test to `replay/final.txt`, with the matching roadnet JSON.
The initially opened timestamp `.txt` file is expected to remain empty.

`control_diagnostics/{train_NNN,validation_NNN,final}.json` records actual green
seconds and maximum continuous queued red seconds for every controlled
roadLink. These are controller diagnostics, not independent vehicle travel
times or proof of physical discharge.

The installed CityFlow replay writer emits a red lane whenever **any** of that
lane's turns is unavailable. A red-looking lane may therefore have a permitted
turn. Interpret it with the movement diagnostics and actual vehicle motion.

## Run and verify

Inside container `tsc`, from `/DaRL/LibSignal`:

```bash
python scripts/test_dqn_spillback_guard.py
python -u run.py --world cityflow \
  --network cityflow_xuancheng_0403h00_odr_guard \
  --agent dqn_spillback_guard --task tsc --dataset onfly \
  --thread_num 1 --ngpu -1 \
  --prefix xuancheng_dqn_lane_max_0403h00_odr_seed0_200 \
  --seed 0 \
  --config configs/tsc/dqn_spillback_guard_xuancheng_0403h00_odr.yml
```

The active background run uses one CityFlow and BLAS/OpenMP thread. Its prefix
is `xuancheng_dqn_lane_max_0403h00_odr_seed0_200`.

## Prelaunch verification

Seven regression tests passed, including actual World transitions, single-lane
non-dilution, final penalty capping, timer idempotence, upstream reward-scope
isolation and original-roadnet selection.

A subsequent historical full-hour test loaded those smoke checkpoints and
completed 3,600 steps. It predates restoration of the forbidden turns and must
not be used as evidence of corrected benchmark performance.

Evidence: `data/output_data/tsc/batch/xuancheng_spillback_guard_smoke2.log`,
`xuancheng_spillback_guard_smoke_fullhour.log`, and their corresponding run
directories under `cityflow_dqn_spillback_guard/`.
