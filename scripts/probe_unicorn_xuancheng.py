"""Evaluate the existing Unicorn checkpoint on its native grid and audit Xuancheng."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET


LIBSIGNAL = Path(__file__).resolve().parents[1]
SCENARIOS = ("0403_h00_odr", "0406_h07_odr")
CHECKPOINT = "Train_MATSC/2026_8_27_16_56_COTRAIN_FULL/model/checkpoint3000.pkl"


def audit_xuancheng(output, native_env):
    source = LIBSIGNAL / "data/raw_data/xuancheng/sumo_converted"
    report = []
    for scenario in SCENARIOS:
        config = source / scenario / f"xuancheng_{scenario}_repaired.sumocfg"
        sim = ET.parse(config).getroot()
        net = ET.parse(config.parent / sim.find("input/net-file").attrib["value"]).getroot()
        movements = defaultdict(set)
        for link in net.findall("connection"):
            if "tl" in link.attrib:
                a = link.attrib
                movements[a["tl"]].add((a["from"], a["fromLane"], a["to"], a["toLane"]))
        phases = defaultdict(set)
        for signal in net.findall("tlLogic"):
            for phase in signal.findall("phase"):
                state = phase.attrib["state"]
                if any(mark in state for mark in "Gg") and "y" not in state.lower():
                    phases[signal.attrib["id"]].add(state)
        report.append({
            "scenario": scenario,
            "sumo_config": str(config),
            "controlled_signals": len(movements),
            "checkpoint_movement_limit": native_env.tls_max_movement_dim,
            "checkpoint_phase_limit": native_env.tls_max_phase_dim,
            "observed_max_movements": max(map(len, movements.values()), default=0),
            "observed_max_green_phases": max(map(len, phases.values()), default=0),
            "movement_overflow": {k: len(v) for k, v in movements.items()
                                  if len(v) > native_env.tls_max_movement_dim},
            "phase_overflow": {k: len(v) for k, v in phases.items()
                               if len(v) > native_env.tls_max_phase_dim},
            "has_configured_detectors": bool(sim.find("input/additional-files") is not None),
            "has_unicorn_scenario_config": False,
        })
    (output / "xuancheng_compatibility.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unicorn-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root, output = args.unicorn_root.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(root))
    import torch
    from evaluator_rl import Evaluator as Learned
    from evaluator_non_rl import Evaluator as Rule
    from models.Unicorn import Unicorn
    from parameters import SUMO_PARAMS
    from utils import set_env

    torch.set_num_threads(1)
    map_name = "grid_network_5_5"
    grid = output / map_name
    grid.mkdir()
    for suffix in ("net.xml", "add.xml", "rou.xml", "sumocfg", "config.json"):
        filename = f"{map_name}{'_' if suffix == 'config.json' else '.'}{suffix}"
        shutil.copyfile(root / "maps" / map_name / filename, grid / filename)
    SUMO_PARAMS.NET_NAME = map_name
    SUMO_PARAMS.NET_PATH = str(grid)
    SUMO_PARAMS.CONFIG_PATH = str(grid / f"{map_name}_config.json")
    SUMO_PARAMS.CO_TRAIN = True
    SUMO_PARAMS.GUI = False
    env = set_env(server_number=79, test=True)
    audit_xuancheng(output, env)
    model = Unicorn(input_dim=env.tls_obs_space, agent_dim=env.tls_agent_space,
                    int_vec_dim=env.tls_int_attr_space, actor_lr=1e-4, critic_lr=1e-4)
    evaluator = Learned(env=env, model=model, exp_dir=str(output), model_name="UNICORN")
    evaluator.load_model(str(root / CHECKPOINT))
    evaluator.local_network.eval()
    evaluator.evaluate(index=0, seed=1000)
    evaluator.output_eval_data()
    for name in ("FIXED", "PRESSURE"):
        evaluator = Rule(env=set_env(server_number=79, test=True),
                         exp_dir=str(output), agent_name=name)
        evaluator.evaluate(index=0, seed=1000)
        evaluator.output_eval_data()


if __name__ == "__main__":
    main()
