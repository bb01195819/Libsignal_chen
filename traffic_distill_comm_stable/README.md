# Stable phase-communication distillation (V4)

This package is derived from `traffic_distill_comm` (V2).  It intentionally
keeps V2's local Transformer, phase-pair incoming/outgoing attention, graph
schema, and graph-balanced loss.  Existing V2 `train.jsonl` and `val.jsonl`
files can therefore be reused for a controlled comparison.

Unchanged V2 components are imported rather than forked.  Every run records
SHA-256 hashes for both packages' implementation files in `config.json`; use
matching source hashes when reproducing a checkpoint.

The changed training recipe adds:

- scenario-interleaved sampling without replacement;
- an indexed lazy JSONL reader so large all-network graphs do not all stay in RAM;
- train-only legal-action label smoothing for hard DQN actions;
- AdamW decay exclusions for bias and normalization vectors;
- exponential-moving-average (EMA) validation and deployment weights;
- `ReduceLROnPlateau` on a mean-plus-worst score normalized by each scenario's initial loss;
- relative-delta early stopping;
- atomic `best.pt` / `last.pt` plus top-k offline candidates;
- both raw and EMA validation metrics in every epoch.

It does **not** enable V3's pressure heuristic, zero-initialized communication,
local auxiliary loss, or fixed cosine schedule.  Those mechanisms remain
separate ablations because the existing synthetic full-V3 result did not beat
the V2-equivalent control.

Run a synthetic plumbing test:

```bash
python -m traffic_distill_comm_stable.train \
  --demo --epochs 3 --output /tmp/comm_stable_demo
```

Reuse an already collected V2 dataset (recommended for a fair A/B test):

```bash
python -m traffic_distill_comm_stable.train \
  --train /path/to/v2_run/train.jsonl \
  --val /path/to/v2_run/val.jsonl \
  --split-by episode --epochs 100 \
  --output /path/to/stable_student
```

Collect fresh graphs and train end-to-end:

```bash
python -m traffic_distill_comm_stable.cityflow_train \
  --manifest traffic_distill/dqn_lane_max_all_cityflow_manifest.json \
  --epochs 100 --output /path/to/stable_cityflow_run
```

`best.pt` uses EMA weights and is selected by offline imitation only.  Use the
retained `candidate_epoch_*.pt` files on a disjoint closed-loop CityFlow
validation seed, select once, and reserve final test seeds for reporting.

There is currently no `--resume` implementation.  Although checkpoints retain
raw/EMA/optimizer/scheduler states for audit and future support, do not resume
naively from `model_state_dict`: it contains EMA weights while optimizer moments
belong to `raw_model_state_dict`.
