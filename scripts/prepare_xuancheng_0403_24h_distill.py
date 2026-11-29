"""Create immutable CityFlow configs and a teacher manifest for 24 hourly DQNs.

The source models are the completed, single-flow, lane-max-reward DQN runs for
2023-04-03.  Every entry is checked for all 119 epoch-200 local checkpoints.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_INTERSECTIONS = 119


MODEL_DIRECTORIES = {
    0: "data/output_data/tsc/cityflow_dqn_lane_max_reward/cityflow_xuancheng_signal_legal_v2_worker0_seed0/xuancheng_0403_latest_h00_dqn_lane_max_reward_simseed0_200/model",
    1: "data/output_data/tsc/cityflow_dqn_lane_max_reward/cityflow_xuancheng_signal_legal_v2_seed0/xuancheng_0403_selected_bottom3_h01_dqn_lane_max_reward_simseed0_200/model",
    2: "data/output_data/tsc/cityflow_dqn_lane_max_reward/cityflow_xuancheng_signal_legal_v2_seed0/xuancheng_0403_selected_bottom3_h02_dqn_lane_max_reward_simseed0_200/model",
    3: "data/output_data/tsc/cityflow_dqn_lane_max_reward/cityflow_xuancheng_signal_legal_v2_seed0/xuancheng_0403_selected_bottom3_h03_dqn_lane_max_reward_simseed0_200/model",
    4: "data/output_data/tsc/cityflow_dqn_lane_max_reward/cityflow_xuancheng_signal_legal_v2_worker1_seed0/xuancheng_0403_latest_h04_dqn_lane_max_reward_simseed0_200/model",
    5: "data/output_data/tsc/cityflow_dqn_lane_max_reward/cityflow_xuancheng_signal_legal_v2_worker2_seed0/xuancheng_0403_latest_h05_dqn_lane_max_reward_simseed0_200/model",
    6: "data/output_data/tsc/cityflow_dqn_lane_max_reward/cityflow_xuancheng_signal_legal_v2_seed0/xuancheng_0403_selected_near_mean_h06_dqn_lane_max_reward_simseed0_200/model",
    7: "data/output_data/tsc/cityflow_dqn_lane_max_reward/cityflow_xuancheng_signal_legal_v2_seed0/xuancheng_0403_selected_top3_h07_dqn_lane_max_reward_simseed0_200/model",
    8: "data/output_data/tsc/cityflow_dqn_lane_max_reward/cityflow_xuancheng_signal_legal_v2_worker0_seed0/xuancheng_0403_latest_h08_dqn_lane_max_reward_simseed0_200/model",
    9: "data/output_data/tsc/cityflow_dqn_lane_max_reward/cityflow_xuancheng_signal_legal_v2_worker1_seed0/xuancheng_0403_latest_h09_dqn_lane_max_reward_simseed0_200/model",
    10: "data/output_data/tsc/cityflow_dqn_lane_max_reward/cityflow_xuancheng_signal_legal_v2_worker2_seed0/xuancheng_0403_latest_h10_dqn_lane_max_reward_simseed0_200/model",
    11: "data/output_data/tsc/cityflow_dqn_lane_max_reward/cityflow_xuancheng_signal_legal_v2_worker2_seed0/xuancheng_0403_latest_h11_dqn_lane_max_reward_simseed0_200/model",
    12: "data/output_data/tsc/cityflow_dqn_lane_max_reward/cityflow_xuancheng_signal_legal_v2_worker1_seed0/xuancheng_0403_latest_h12_dqn_lane_max_reward_simseed0_200/model",
    13: "data/output_data/tsc/cityflow_dqn_lane_max_reward/cityflow_xuancheng_signal_legal_v2_worker0_seed0/xuancheng_0403_latest_h13_dqn_lane_max_reward_simseed0_200/model",
    14: "data/output_data/tsc/cityflow_dqn_lane_max_reward/cityflow_xuancheng_signal_legal_v2_worker1_seed0/xuancheng_0403_latest_h14_dqn_lane_max_reward_simseed0_200/model",
    15: "data/output_data/tsc/cityflow_dqn_lane_max_reward/cityflow_xuancheng_signal_legal_v2_worker2_seed0/xuancheng_0403_latest_h15_dqn_lane_max_reward_simseed0_200/model",
    16: "data/output_data/tsc/cityflow_dqn_lane_max_reward/cityflow_xuancheng_signal_legal_v2_worker0_seed0/xuancheng_0403_latest_h16_dqn_lane_max_reward_simseed0_200/model",
    17: "data/output_data/tsc/cityflow_dqn_lane_max_reward/cityflow_xuancheng_signal_legal_v2_worker2_seed0/xuancheng_0403_latest_h17_dqn_lane_max_reward_simseed0_200/model",
    18: "data/output_data/tsc/cityflow_dqn_lane_max_reward/cityflow_xuancheng_signal_legal_v2_worker1_seed0/xuancheng_0403_latest_h18_dqn_lane_max_reward_simseed0_200/model",
    19: "data/output_data/tsc/cityflow_dqn_lane_max_reward/cityflow_xuancheng_signal_legal_v2_seed0/xuancheng_0403_selected_near_mean_h19_dqn_lane_max_reward_simseed0_200/model",
    20: "data/output_data/tsc/cityflow_dqn_lane_max_reward/cityflow_xuancheng_signal_legal_v2_seed0/xuancheng_0403_selected_near_mean_h20_dqn_lane_max_reward_simseed0_200/model",
    21: "data/output_data/tsc/cityflow_dqn_lane_max_reward/cityflow_xuancheng_signal_legal_v2_worker0_seed0/xuancheng_0403_latest_h21_dqn_lane_max_reward_simseed0_200/model",
    22: "data/output_data/tsc/cityflow_dqn_lane_max_reward/cityflow_xuancheng_signal_legal_v2_worker1_seed0/xuancheng_0403_latest_h22_dqn_lane_max_reward_simseed0_200/model",
    23: "data/output_data/tsc/cityflow_dqn_lane_max_reward/cityflow_xuancheng_signal_legal_v2_worker0_seed0/xuancheng_0403_latest_h23_dqn_lane_max_reward_simseed0_200/model",
}


def flow_path(hour: int) -> str:
    name = "first_hour" if hour == 0 else f"hour{hour:02d}"
    return f"raw_data/xuancheng/flow_2023_04_03_{name}_cityflow_od_repaired_signal_legal_v2.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        default="traffic_distill/xuancheng_0403_24singleflow_lane_max_manifest.json",
    )
    args = parser.parse_args()
    entries = []
    config_directory = ROOT / "configs/sim/distill_xuancheng_0403_24h"
    config_directory.mkdir(parents=True, exist_ok=True)

    for hour in range(24):
        model_directory = ROOT / MODEL_DIRECTORIES[hour]
        missing = [rank for rank in range(EXPECTED_INTERSECTIONS)
                   if not (model_directory / f"200_{rank}.pt").is_file()]
        if missing:
            raise FileNotFoundError(
                f"h{hour:02d} teacher is incomplete: missing {len(missing)} checkpoints"
            )
        relative_flow = flow_path(hour)
        if not (ROOT / "data" / relative_flow).is_file():
            raise FileNotFoundError(ROOT / "data" / relative_flow)
        config_relative = f"configs/sim/distill_xuancheng_0403_24h/h{hour:02d}.cfg"
        config = {
            "network": "xuancheng",
            "interval": 1.0,
            "seed": 0,
            "dir": "data/",
            "roadnetFile": "raw_data/xuancheng/roadnet_xuancheng250319_signal_legal_v2.json",
            "flowFile": relative_flow,
            "rlTrafficLight": True,
            "saveReplay": False,
        }
        (ROOT / config_relative).write_text(
            json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        entries.append({
            "network_id": f"xuancheng_0403_h{hour:02d}",
            "sim_config": config_relative,
            "model_config": "configs/tsc/dqn_lane_max_reward_xuancheng_0403h00.yml",
            "model_directory": MODEL_DIRECTORIES[hour],
            "checkpoint_episode": 200,
            "expected_intersections": EXPECTED_INTERSECTIONS,
        })

    manifest = {
        "description": (
            "All 24 repaired and signal-legal Xuancheng 2023-04-03 hourly flows, "
            "each paired with its completed single-flow DQN lane-max-reward teacher."
        ),
        "networks": entries,
    }
    destination = ROOT / args.manifest
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {destination} with {len(entries)} complete teachers")


if __name__ == "__main__":
    main()
