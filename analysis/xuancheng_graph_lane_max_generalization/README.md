# Xuancheng graph lane-max DQN generalization

Two distinct experiments are maintained:

- `dqn_graph_lane_max_reward` is the strict matched encoder ablation.  It has
  the same raw incoming lane-count and phase observation, lane-max reward,
  DQN target loss and training settings as `dqn_lane_max_reward`.  Its only
  policy change is the local lane/movement GNN with shared message passing and
  permutation-invariant pooling.  It selects a per-intersection hidden width
  whose parameter count is closest to that intersection's flat DQN.
- `dqn_graph_lane_max_reward_full_state` is the earlier full paper-style state
  experiment.  It also reads normalised queue/downstream/movement features and
  uses hidden width 64; it must not be interpreted as an encoder-only result.

The historical full-state h20 job started before its rename retains its old
output path and prefix.  After it completes successfully, the matched h20
queue trains seeds 0, 1 and 2 in sequence without automatic evaluation.
