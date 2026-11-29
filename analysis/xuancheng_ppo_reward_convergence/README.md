# Xuancheng PPO reward convergence

This figure uses all 200 TRAIN and per-episode TEST rewards from the repaired
LibSignal PPO runs on the signal-legal v2 Xuancheng road network. Higher
(less-negative) reward is better. Thin lines are raw episode values; thick
lines are trailing 10-episode means.

## Reproduce

```bash
cd /home/m153040019/LibSignal/analysis/xuancheng_ppo_reward_convergence
python3 extract_ppo_rewards.py
gnuplot -e "TERM_KIND='png'; OUTPUT_FILE='ppo_reward_convergence.png'" plot_ppo_rewards.gp
gnuplot -e "TERM_KIND='svg'; OUTPUT_FILE='ppo_reward_convergence.svg'" plot_ppo_rewards.gp
```

The source logs are:

- `data/output_data/tsc/batch/xuancheng_ppo_0403h07_seed0_200ep.log`
- `data/output_data/tsc/batch/xuancheng_ppo_0403h20_seed0_200ep.log`

`ppo_reward_summary.csv` reports the first/last-window means, last-50-episode
linear slope, and best moving-average episode. These are imitation-independent
training diagnostics, not proof of traffic-policy generalization.

## Interpretation

- h20 is already on a plateau: its best TEST MA(10) occurs at episode 140,
  while the final MA(10) is worse. Extending beyond 200 episodes is unlikely
  to help without changing the learning setup.
- h07 improves strongly early, then mostly plateaus after about episode 150.
  Its last-50 TEST slope is slightly positive, but the change is small compared
  with episode noise and TRAIN reward no longer improves consistently.
- Therefore, 200 episodes are enough to expose the present plateau for both
  flows. The h07 policy is still poor in traffic terms; more episodes alone
  should not be treated as the primary fix.
- These runs use one seed per flow. Multiple seeds are required before making
  a statistically strong convergence claim.
