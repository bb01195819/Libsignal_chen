"""Compare Graph v3 single-flow, 24-hour training and local-only node updates."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import time

import yaml

from run_xuancheng_feature_pilot import GRAPH_V3, ROOT, Pilot


SEEN_FLOWS = ("0403h20", "0403h07")
UNSEEN_FLOWS = ("0404h07", "0402h08", "0407h09")
CONFIG = ROOT / "configs/tsc/dqn_graph_lane_max_reward_equivariant_v3_xuancheng_0403_24h.yml"
WORKSPACE = ROOT / "data/graph_v3_multiflow_workspace"
FULL_RUN = "xuancheng_graph_lane_max_reward_equivariant_v3_0403_24h_seed0_200"
SINGLE = ("graph_v3_h20", GRAPH_V3, "h20", None)
FULL = ("graph_v3_24h", GRAPH_V3, "all", None)
LOCAL = ("graph_v3_24h_local", GRAPH_V3, "all", None)
LOCAL_NODE_UPDATES = {"graph_v3_local_node_updates": True}
INTERSECTIONS = 119


def checkpoint_files(directory, episode):
    return [directory / f"{episode}_{rank}.pt" for rank in range(INTERSECTIONS)]


def wait_for_full_train(pilot, directory, pid):
    log = WORKSPACE / "logs" / f"{FULL_RUN}_docker.log"
    process = Path(f"/proc/{pid}/cmdline")
    pilot.event(f"Awaiting the already-running Graph v3 24h checkpoint at {directory}")
    while True:
        finished = log.is_file() and "Total time taken:" in log.read_text(errors="replace")
        if finished and all(file.is_file() for file in checkpoint_files(directory, 200)):
            return
        try:
            alive = FULL_RUN.encode() in process.read_bytes().split(b"\x00")
        except FileNotFoundError:
            alive = False
        if not alive:
            raise RuntimeError(f"Existing Graph v3 24h run ended without a complete checkpoint; inspect {log}")
        time.sleep(30)


def write_json_once(path, data):
    if path.is_file() and json.loads(path.read_text()) != data:
        raise ValueError(f"Existing manifest differs: {path}")
    if not path.is_file():
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(data, indent=2) + "\n")
        temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full-train-pid", type=int, help="PID of the existing 24h run in this container")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not args.smoke and args.full_train_pid is None:
        parser.error("--full-train-pid is required for a formal run")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    pilot = Pilot(output, args.smoke, independent_space=True)
    flows = SEEN_FLOWS[:1] if args.smoke else (*SEEN_FLOWS, *UNSEEN_FLOWS)
    seeds = (0,) if args.smoke else tuple(range(5))
    schedule = yaml.safe_load(CONFIG.read_text())["world"]["train_flow_files"]
    if len(schedule) != 24 or len(set(schedule)) != 24:
        raise ValueError(f"Expected 24 distinct training flows in {CONFIG}")
    for file in schedule:
        if not (ROOT / "data" / file).is_file():
            raise FileNotFoundError(file)
    demand = pilot.check_waiting_roadnet(flows)
    graph_dir = f"cityflow_{GRAPH_V3}"
    single_dir = (pilot.job_root / graph_dir / "cityflow_xuancheng_graph_lane_max_equivariant_v3_h20"
                  / "xuancheng_graph_lane_max_reward_equivariant_v3_0403h20_seed0_200/model")
    full_dir = (WORKSPACE / "output_data/tsc" / graph_dir
                / "cityflow_xuancheng_graph_lane_max_equivariant_v3_0403_24h" / FULL_RUN / "model")
    if not all(file.is_file() for file in checkpoint_files(single_dir, 200)):
        raise FileNotFoundError(f"Incomplete h20 checkpoint: {single_dir}")
    write_json_once(output / "design.json", {
        "training_flow_schedule": schedule, "training_world_seed": 0, "model_seed": 42,
        "local_train_episodes": pilot.episodes, "local_model_overrides": LOCAL_NODE_UPDATES,
        "eval_flows": list(flows), "unseen_eval_flows": [flow for flow in flows if flow in UNSEEN_FLOWS],
        "evaluation_world_seeds": list(seeds), "episode_length_seconds": pilot.steps,
    })
    local = pilot.run_job(LOCAL, model_overrides=LOCAL_NODE_UPDATES, train_flow_files=schedule)
    models = [(SINGLE, single_dir, 200, None),
              (LOCAL, Path(local["checkpoint_dir"]), pilot.episodes, LOCAL_NODE_UPDATES)]
    if not args.smoke:
        wait_for_full_train(pilot, full_dir, args.full_train_pid)
        models.insert(1, (FULL, full_dir, 200, None))
    checkpoints = {}
    for variant, directory, episode, overrides in models:
        digest = hashlib.sha256()
        for file in checkpoint_files(directory, episode):
            digest.update(hashlib.sha256(file.read_bytes()).digest())
        checkpoints[variant[0]] = {"directory": str(directory), "episode": episode,
                                   "model_overrides": overrides, "weights_sha256_by_rank": digest.hexdigest()}
    write_json_once(output / "evaluation_lock.json", checkpoints)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(pilot.run_job, variant, flow, seed, checkpoint_episode=episode,
                            checkpoint_dir=directory, model_overrides=overrides)
                for variant, directory, episode, overrides in models for flow in flows for seed in seeds]
        rows = [job.result() for job in jobs]
    if not args.smoke and any(row["eligible_demand"] != demand[row["flow"]]["demand"] for row in rows):
        raise ValueError("Evaluation demand differs from the roadnet preflight")
    pilot.summarize(rows)
    if not args.smoke:
        rates = {(row["variant"], row["flow"], row["simulator_seed"]): row["completion_pct"] for row in rows}
        with (output / "paired_completion.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["flow", "world_seed", "full_24h_minus_h20_pp", "full_24h_minus_local_nodes_pp"])
            for flow in flows:
                for seed in seeds:
                    full = rates[FULL[0], flow, seed]
                    writer.writerow([flow, seed, full - rates[SINGLE[0], flow, seed],
                                     full - rates[LOCAL[0], flow, seed]])
    pilot.event(f"Graph v3 comparison complete: evaluations={len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
