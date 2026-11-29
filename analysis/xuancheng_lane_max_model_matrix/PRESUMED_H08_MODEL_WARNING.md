# Presumed h08 model identity warning

Model path (legacy name):

`data/output_data/tsc/cityflow_dqn_lane_max_reward/cityflow_xuancheng_signal_legal_v2_seed0/xuancheng_0403_selected_top3_h07_run2_dqn_lane_max_reward_simseed0_200/model`

Status: **presumed h08 single-flow, uncertain**.

Do not treat this checkpoint as a verified h07 model. The training job ran
concurrently with other hourly jobs that mutated the same CityFlow
configuration file.

The strongest diagnostic evidence points to the CityFlow engine loading h08
traffic while the completion metric retained the h07 demand definition:

- h07 demand: 35,284
- h08 demand: 24,522
- difference: 10,762
- throughout the run, `completion numerator - corrected throughput` was
  exactly 10,762

The episode-200 final line reported corrected throughput 14,953. If the engine
used h08 as indicated, the corresponding completion rate is
`14,953 / 24,522 = 60.98%`, rather than the logged 72.88%.

The evidence is strong but indirect because the per-process runtime CityFlow
configuration was not preserved. Keep the original directory name for path
compatibility, and label the model in reports as:

`Presumed h08 single-flow (uncertain; config-race affected)`

