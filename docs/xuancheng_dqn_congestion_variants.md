# Xuancheng DQN congestion variants

These variants isolate seven hypotheses. They all use the original Xuancheng
roadnet and the signal-legal 2023-04-03 00:00 flow. No training is launched by
adding these files.

| Agent | Only change | What it can establish |
|---|---|---|
| `dqn_lane_occupancy_reward` | Per-lane geometry-normalized persistent occupancy penalty | Tests whether the old road-level averaging hid one full sibling lane; learning is not guaranteed |
| `dqn_lane_queue_reward` | Per-lane penalty after at least 10 waiting vehicles persist | Tests the screenshot's absolute-queue hypothesis independently of estimated road capacity; learning is not guaranteed |
| `dqn_upstream_queue_reward` | Penalizes persistent feeder queues beyond a short incoming road | Tests the credit-assignment hypothesis where spillback reaches an upstream uncontrolled junction; learning is not guaranteed |
| `dqn_congestion_observation` | Adds local occupancy/duration, short-feeder queue, movement red time and downstream occupancy | Tests whether missing state caused poor decisions; requires a fresh checkpoint |
| `dqn_max_red_guard` | Route-aware hard service after 120 seconds of demanded red | Guarantees a legal green opportunity within the threshold plus decision/clearance latency, but cannot guarantee discharge into a blocked downstream lane |
| `dqn_queue_clear_guard` | Gives a persistently queued lane a compatible phase and holds it for at most 30 seconds | Guarantees a bounded clearance attempt; cannot identify an exact turn when CityFlow route metadata is missing |
| `dqn_downstream_guard` | Rejects a proposed phase whose receiving lane is full when a demanded safe phase exists | Prevents avoidable release into a full downstream lane; falls back to DQN if every receiving lane is blocked |

`dqn_lane_max_reward` is a separate controlled ablation of the final bundled
guard experiment. It uses the exact same local worst-lane capacity estimate,
85%/70% hysteresis, 30-second grace period, weight 12 and cap 10, but retains
the original DQN observation and action selection. It therefore has no feeder
context, movement-red/current-green observation, forced 120-second service, or
10-second minimum-green hold.

The action guards query CityFlow vehicle route metadata at decision time, so
vehicles sharing one start lane are assigned to their actual next road. Missing
metadata uses a conservative lane-level fallback and is counted in diagnostics.
Each episode diagnostic also records `actual_vehicle_crossings` per roadLink,
computed from LibSignal's vehicle trajectories. A green roadLink with zero
crossings indicates downstream supply/gridlock rather than signal starvation.

The screenshot location is controlled intersection `34180200006536`. All 16
roadLinks there are covered by selectable phases. In the old replay, lane color
was not reliable evidence that every turn was red: CityFlow can color a lane red
when only one of its turns is unavailable. Use roadLink green time and actual
vehicle crossings for the final decision.

## Validation before training

Run the deterministic tests inside the existing container:

```bash
docker exec tsc bash -lc \
  'cd /DaRL/LibSignal && python scripts/test_dqn_congestion_variants.py'
```

They validate the two reward triggers, observation fields, route-aware max-red
selection, upstream reward attribution, bounded queue-clear hold, downstream blocking, and complete phase
coverage at the target intersection. These are logic tests, not performance
claims.

## Future isolated runs

Use network `cityflow_xuancheng_signal_legal` and exactly one agent/config pair.
For example, the hard max-red experiment would be:

```bash
python run.py \
  --world cityflow \
  --network cityflow_xuancheng_signal_legal \
  --agent dqn_max_red_guard \
  --task tsc \
  --dataset onfly \
  --thread_num 1 \
  --ngpu -1 \
  --prefix xuancheng_dqn_max_red_guard_seed0 \
  --seed 0 \
  --config configs/tsc/dqn_max_red_guard_xuancheng.yml
```

Replace both the agent and YAML name for the other six variants. Run them
sequentially because LibSignal rewrites the selected simulator cfg's replay
paths when a run starts.
