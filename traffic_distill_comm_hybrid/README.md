# V5: teacher-guided outcome-aware communication policy

`traffic_distill_comm_hybrid` is the V5 research prototype.  It starts from a
V4 `traffic_distill_comm_stable` EMA actor, then fine-tunes that actor on
student-controlled CityFlow rollouts with a centralized graph critic.

The minimized training objective is

```text
PPO clipped policy loss
+ value loss
- policy entropy
+ annealed hard-teacher cross entropy
```

The teacher term is a regularizer, not the traffic objective.  Its coefficient
is annealed so a student that finds a better policy is not permanently forced
back to the DQN action.  Learning rate controls update size and is deliberately
separate from this coefficient.

## What is new relative to V4

- CityFlow is controlled by the stochastic student during training.
- Frozen DQN teachers are queried on those same student-visited states.
- A permutation-invariant centralized critic pools variable-size graph state.
- Critic targets do not backpropagate through the V4 actor latent by default;
  actor and critic also have separate learning rates and gradient clipping.
- Actor PPO ratio clipping and optional value clipping are independent.  Value
  clipping is off by default because raw traffic returns are not on the `0.2`
  probability-ratio scale.
- PPO ratios are computed per junction, averaged within each graph, and then
  averaged over graphs; joint action probabilities are never multiplied.
- The default traffic cost includes every scheduled-but-not-completed vehicle,
  plus configurable queue/spillback shaping and a terminal backlog penalty.
- Hybrid checkpoints contain actor, critic, optimizer, rollout/update counters,
  reward definition, provenance and RNG state.  Deployment loads only the actor
  and never requires a DQN teacher.
- Multi-network collection keeps only one CityFlow World and its local DQNs in
  memory at a time.  Large graph observations are written to a per-update JSONL
  shard and lazily reparsed for PPO minibatches; successful runs delete these
  shards unless `--keep-rollout-snapshots` is requested.
- Every network and every `--train-seeds` value is collected under one behavior
  policy version before an update.  Teacher construction is isolated from the
  actor RNG, so changing teacher count does not silently change sampled actions.
- The default episode is 360 decisions at 10 simulator ticks (3600 ticks).
  Training fails fast if that horizon omits scheduled demand, or if the action
  interval cannot finish the network's yellow/clearance state.  A shortened
  smoke test requires an explicit `--allow-partial-demand-horizon`.

V5 does not modify V4 or its offline JSONL trainer.  Static teacher snapshots
cannot provide on-policy actions, old log probabilities, rewards, next states
or episode boundaries, so they are not valid PPO data.

## Intended workflow

1. Train V4 offline and choose a V4 EMA checkpoint without using final-test
   flows or seeds.
2. Run V5 online fine-tuning on training flows/seeds.
3. Rerank saved candidates on disjoint closed-loop validation flows/seeds.
4. Evaluate the selected checkpoint once on untouched final-test scenarios.

Example (small plumbing run; not evidence of improved traffic):

```bash
python -m traffic_distill_comm_hybrid.online_train \
  --actor-checkpoint /path/to/v4/best.pt \
  --manifest traffic_distill/dqn_smoke_manifest.json \
  --networks hz4x4 \
  --output /tmp/hybrid-v5-smoke \
  --updates 1 --rollout-decisions 8 --ppo-epochs 1 \
  --allow-partial-demand-horizon
```

Evaluate without teachers:

```bash
python -m traffic_distill_comm_hybrid.cityflow_evaluate \
  --checkpoint /tmp/hybrid-v5-smoke/last.pt \
  --manifest traffic_distill/dqn_smoke_manifest.json \
  --network hz4x4 \
  --output /path/inside/cityflow/data/eval_v5 --seed 2 --steps 80
```

The evaluator reads the training horizon and action interval from the
checkpoint and rejects accidental mismatches.  Use
`--allow-horizon-mismatch` only for an explicitly labelled diagnostic.  A
manifest whose last departure is later than tick 3599 needs a correspondingly
longer `--rollout-decisions` value; the trainer reports this instead of silently
optimizing only an early slice of the flow.  For a formal run, omit the partial
horizon flag and use multiple seeds such as `--train-seeds 0 1 2`; these seeds
are all collected before each shared-policy update.

## Reward and metric safety

At a decision time, let `eligible` be scheduled demand and `completed` use the
CityFlow `include_waiting=True` definition.  The primary backlog is
`eligible - completed`.  Its time integral is a censored total-time-spent cost:
vehicles left active or waiting at the horizon still hurt the objective.  This
avoids the common failure where completed-only mean travel time looks good
because difficult vehicles were never completed.

Queue and spillback are shaping terms, not replacements for the completion-aware
cost.  Normalizers are fixed before rollout from scenario demand/capacity and
must not depend on the policy's current performance.  Legal phase, clearance,
minimum-green and other operational constraints remain hard environment/action
mask responsibilities rather than soft reward promises.

`best_training_return.pt` is the exact behavior policy that generated its
recorded return; it is saved before updating on that rollout.  It is still only
a training diagnostic, not a valid claim of generalization, and must be
reranked using held-out closed-loop traffic validation.  `last.pt` is the
post-update final policy and has not yet generated a scored rollout.  The
teacher-free evaluator reports the matching reward components, censored total
time spent, completion, queue, spillback, and completed-only travel time.

## Current status

This package is an implementation prototype.  It has unit tests for masking,
graph-balanced PPO, GAE, reward accounting, V4 actor loading, variable-size
critic pooling, horizon checks, and action-boundary checks.  Short real
CityFlow runs have verified plumbing only.  It has not yet demonstrated a lower
travel time or higher completion rate than V1--V4 or the DQN teachers.  Those
claims require paired multi-seed CityFlow experiments and the documented
ablations.  Automatic held-out validation selection and verified resume are not
implemented yet.
