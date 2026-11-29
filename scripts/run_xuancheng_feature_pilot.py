"""Train and evaluate one seed of each Xuancheng feature-pilot condition."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import random
import shutil
import statistics
import subprocess
import sys

import yaml


ROOT = Path(__file__).resolve().parents[1]
NETWORK = "xuancheng_feature_pilot"
COMM = "dqn_flat_lane_max_neighbor_comm"
GRAPH_V3 = "dqn_graph_lane_max_reward_equivariant_v3"
MODELS = {
    COMM: "dqn_flat_lane_max_neighbor_comm_xuancheng_0403h20",
    GRAPH_V3: "eval_dqn_graph_lane_max_reward_equivariant_v3_xuancheng",
    "ppo": "ppo_xuancheng_0403h20",
    "colight": "colight_xuancheng_0403h00_odr",
    "dqn": "dqn",
    "fixedtime": "fixedtime",
    "maxpressure": "maxpressure",
    "dqn_lane_max_reward": "dqn_lane_max_reward_xuancheng_0403h00",
}
VARIANTS = (
    ("comm_all_existing", COMM, "all", []),
    ("comm_all_recent", COMM, "all", ["recent"]),
    ("comm_all_space", COMM, "all", ["space"]),
    ("comm_all_both", COMM, "all", ["recent", "space"]),
    ("ppo_all_original", "ppo", "all", []),
    ("ppo_all_both", "ppo", "all", ["recent", "space"]),
    ("dqn_all_original", "dqn", "all", None),
    ("colight_all_original", "colight", "all", None),
    ("comm_h20_existing", COMM, "h20", []),
    ("comm_h20_both", COMM, "h20", ["recent", "space"]),
)
TEST_FLOWS = ("0403h20", "0403h07", "0406h20", "0402h03", "0406h07", "0407h07")
CONFIRM_FLOWS = (*TEST_FLOWS, "0401h07", "0405h07")
VALIDATION_FLOWS = ("0404h07", "0407h10")
CONFIRM_VARIANTS = tuple(v for v in VARIANTS if v[0] in {"comm_all_existing", "comm_h20_existing"})
SEED42_PILOT = "xuancheng_feature_pilot_seed42_20261122"
WAITING_BASELINE = next(v for v in VARIANTS if v[0] == "comm_h20_existing")
WAITING_VARIANTS = (
    ("comm_h20_wait_only", COMM, "h20", ["wait_only"]),
    ("comm_h20_wait_with_space", COMM, "h20", ["wait_with_space"]),
)
WAITING_DEV_FLOWS = ("0403h20", "0406h07", "0407h07")
WAITING_TEST_FLOWS = ("0404h08", "0406h08")
WAITING_PILOT = "xuancheng_waiting_seed42_20261123"
INDEPENDENT_VARIANT = ("comm_h20_wait_plus_space", COMM, "h20", ["wait_plus_space"])
WAIT_TAIL_VARIANT = ("comm_h20_wait_plus_tail", COMM, "h20", ["wait_plus_tail"])
GRAPH_V3_VARIANT = ("graph_v3_h20", GRAPH_V3, "h20", None)
INDEPENDENT_DEV_FLOWS = ("0403h20", *WAITING_TEST_FLOWS)
INDEPENDENT_TEST_FLOWS = ("0402h07", "0407h08")
INDEPENDENT_GATES = {"held_out_min_delta_pp": 2, "min_positive_seeds": 4,
                     "origin_max_drop_pp": 1}
RULES = (
    ("fixedtime", "fixedtime", None, None),
    ("maxpressure", "maxpressure", None, None),
    ("capacity_pressure", "maxpressure", None, None),
)
HISTORICAL = {
    "existing_local_h20": (
        "dqn_lane_max_reward",
        "cityflow_xuancheng_signal_legal_v2_seed0/"
        "xuancheng_0403_selected_near_mean_h20_dqn_lane_max_reward_simseed0_200/model",
    ),
    "existing_comm_h20": (
        COMM,
        "cityflow_xuancheng_flat_lane_max_neighbor_comm_h20/"
        "xuancheng_flat_lane_max_neighbor_comm_0403h20_seed0_200/model",
    ),
}
METRICS = re.compile(
    r"Final Travel Time is ([\d.]+), mean rewards: [-\d.]+, queue: ([\d.]+), "
    r"delay: ([\d.]+), throughput: (\d+), legacy_throughput: \d+, "
    r"completion: (\d+)/(\d+) \([\d.]+%\)"
)


def flow_file(key):
    hour = key[-2:]
    label = "first_hour" if hour == "00" else f"hour{hour}"
    return f"raw_data/xuancheng/flow_2023_{key[:2]}_{key[2:4]}_{label}_cityflow_od_repaired_signal_legal_v2.json"


def training_flows(regime):
    if regime == "h20":
        return [flow_file("0403h20")]
    hours = list(range(24))
    return [flow_file(f"0403h{hour:02}") for hour in hours * 8 + hours[::3]]


class Pilot:
    def __init__(self, output, smoke, confirmation=False, train_seed=42, waiting=False,
                 independent_space=False):
        self.output = output
        self.episodes = (2 if confirmation else 1) if smoke else 200
        self.steps = 60 if smoke else 3600
        self.tag = output.name
        self.smoke = smoke
        self.confirmation = confirmation
        self.train_seed = train_seed
        self.waiting = waiting or independent_space
        self.independent_space = independent_space
        self.milestones = (1,) if smoke else (50, 100, 150)
        self.template = ROOT / "configs/sim/cityflow_xuancheng_lane_max_matrix_template.cfg"
        self.job_root = ROOT / "data/output_data/tsc"
        self.diagnostic_flows = {}

    def prepare_diagnostic_flows(self):
        early = json.loads((ROOT / "data" / flow_file("0403h07")).read_text())
        evening = json.loads((ROOT / "data" / flow_file("0403h20")).read_text())
        if any(row["startTime"] != row["endTime"] for row in early + evening):
            raise ValueError("Diagnostic sampling expects one vehicle per flow record")
        rng = random.Random(42)
        order = rng.sample(range(len(early)), len(early))
        samples = {}
        for percentage in (40, 70):
            keep = sorted(order[:round(len(early) * percentage / 100)])
            samples[f"h07_{percentage}pct"] = [early[i] for i in keep]
        bins = []
        for schedules in (early, evening):
            grouped = defaultdict(list)
            for index, trip in enumerate(schedules):
                grouped[int(trip["startTime"] // 60)].append(index)
            bins.append(grouped)
        amounts = {minute: min(len(bins[0][minute]), len(bins[1][minute]))
                   for minute in set(bins[0]) | set(bins[1])}
        for name, schedules, grouped in zip(("h07", "h20"), (early, evening), bins):
            keep = sorted(i for minute in sorted(amounts)
                          for i in rng.sample(grouped[minute], amounts[minute]))
            samples[f"{name}_matched_departures"] = [schedules[i] for i in keep]
        for name, schedules in samples.items():
            path = self.output / f"{name}.json"
            content = json.dumps(schedules)
            if path.exists():
                if path.read_text() != content:
                    raise ValueError(f"Existing diagnostic flow differs: {path}")
            else:
                path.write_text(content)
            self.diagnostic_flows[name] = str(path.relative_to(ROOT / "data"))

    def check_inputs(self):
        if self.independent_space:
            tests = (*INDEPENDENT_DEV_FLOWS, *INDEPENDENT_TEST_FLOWS)
            training = training_flows("h20")
        elif self.waiting:
            tests = (*WAITING_DEV_FLOWS, *WAITING_TEST_FLOWS)
            training = training_flows("h20")
        else:
            tests = (*CONFIRM_FLOWS, *VALIDATION_FLOWS) if self.confirmation else TEST_FLOWS
            training = training_flows("all")
        for flow in set(training) | {flow_file(key) for key in tests}:
            if not (ROOT / "data" / flow).is_file():
                raise FileNotFoundError(flow)

    def check_waiting_roadnet(self, flows=(*WAITING_DEV_FLOWS, *WAITING_TEST_FLOWS)):
        config = json.loads(self.template.read_text())
        roadnet = json.loads((ROOT / config["dir"] / config["roadnetFile"]).read_text())
        allowed = set()
        candidate = set()
        empty_actions = 0
        for node in roadnet["intersections"]:
            phases = node.get("trafficLight", {}).get("lightphases", [])
            links = node["roadLinks"]
            physical = {(link["startRoad"], link["endRoad"])
                        for link in links if link["laneLinks"]}
            if node["virtual"] or len(phases) <= 1:
                allowed.update(physical)
                candidate.update(physical)
                continue
            for index, phase in enumerate(phases):
                pairs = {(links[j]["startRoad"], links[j]["endRoad"])
                         for j in phase["availableRoadLinks"] if links[j]["laneLinks"]}
                allowed.update(pairs)
                if index > 0:
                    candidate.update(pairs)
                    empty_actions += not pairs
        details = {"roadnet": config["roadnetFile"], "empty_candidate_actions": empty_actions,
                   "flows": {}}
        for flow in flows:
            path = ROOT / "data" / flow_file(flow)
            rows = json.loads(path.read_text())
            if any(row["startTime"] != row["endTime"] or not 0 <= row["startTime"] < 3600
                   for row in rows):
                raise ValueError(f"{flow}: unexpected departure schedule")
            transitions = [set(zip(row["route"], row["route"][1:])) for row in rows]
            invalid = sum(not pairs.issubset(allowed) for pairs in transitions)
            if invalid:
                raise ValueError(f"{flow}: {invalid} trips include unavailable road transitions")
            details["flows"][flow] = {
                "demand": len(rows),
                "trips_with_phase_zero_only_transition": sum(
                    not pairs.issubset(candidate) for pairs in transitions
                ),
            }
        (self.output / "roadnet_preflight.json").write_text(json.dumps(details, indent=2) + "\n")
        return details["flows"]

    def event(self, message):
        line = f"{datetime.now().astimezone().isoformat(timespec='seconds')} {message}"
        print(line, flush=True)
        with (self.output / "pilot.log").open("a") as out:
            out.write(line + "\n")

    def artifact(self, agent, label, tag=None):
        return self.job_root / f"cityflow_{agent}" / NETWORK / f"{tag or self.tag}_{label}"

    def run_job(self, variant, flow=None, simulator_seed=0, checkpoint_episode=None,
                checkpoint_tag=None, checkpoint_dir=None, model_overrides=None,
                train_flow_files=None):
        name, agent, regime, features = variant
        training = flow is None
        rule = regime is None
        checkpoint_episode = checkpoint_episode or self.episodes
        label = f"{name}_train" if training else f"{name}_{flow}_sim{simulator_seed}"
        if not training and checkpoint_episode != self.episodes:
            label += f"_ep{checkpoint_episode}"
        directory = self.output / label
        artifact = self.artifact(agent, label)
        done = directory / "done.json"
        if done.is_file():
            return json.loads(done.read_text())
        if directory.exists() or artifact.exists():
            raise RuntimeError(f"Incomplete job already exists: {directory}; use a new batch name")
        directory.mkdir()
        config = directory / "experiment.yml"
        simulator_config = directory / "cityflow.cfg"
        shutil.copyfile(self.template, simulator_config)
        settings = {
            "includes": [f"configs/tsc/{MODELS[agent]}.yml"],
            "world": {"saveReplay": False},
            "trainer": {
                "episodes": self.episodes, "steps": self.steps, "test_steps": self.steps,
                "action_interval": 10, "test_when_train": False,
                "memory_guard": training, "pilot_diagnostics": not training,
                "pilot_queue_head_diagnostics": self.waiting and not training,
                "pilot_phase_diagnostics": self.independent_space and not training,
            },
            "model": {"train_model": training, "test_model": not training, "load_model": False},
            "logger": {"save_rate": 200},
        }
        if training:
            settings["world"]["train_flow_files"] = (
                training_flows(regime) if train_flow_files is None else train_flow_files
            )
            if self.confirmation:
                settings["trainer"]["checkpoint_episodes"] = list(self.milestones)
        if features is not None:
            settings["model"]["pilot_features"] = features
        if model_overrides is not None:
            settings["model"].update(model_overrides)
        if name == "capacity_pressure":
            settings["model"]["pilot_capacity_pressure"] = True
        if self.smoke:
            settings["trainer"]["learning_start"] = -1 if agent == "ppo" else 1
            smoke_batch = (model_overrides or {}).get("batch_size", 2)
            settings["model"]["batch_size"] = smoke_batch
            if agent != "ppo":
                settings["trainer"]["learning_start"] = smoke_batch - 1
            if agent == "ppo":
                settings["model"]["update_interval"] = 6
        config.write_text(yaml.safe_dump(settings, sort_keys=False))
        command = [
            sys.executable, "run.py", "--world", "cityflow", "--network", NETWORK,
            "--agent", agent, "--thread_num", "1", "--seed", str(self.train_seed),
            "--world_seed", str(simulator_seed), "--prefix", f"{self.tag}_{label}",
            "--config", str(config), "--sim_config", str(simulator_config),
        ]
        if not training:
            command += ["--flow_file", self.diagnostic_flows.get(flow) or flow_file(flow)]
            if not rule:
                if checkpoint_dir is not None:
                    checkpoint = checkpoint_dir
                elif name in HISTORICAL:
                    checkpoint = self.job_root / f"cityflow_{agent}" / HISTORICAL[name][1]
                else:
                    checkpoint = self.artifact(agent, f"{name}_train", checkpoint_tag) / "model"
                command += ["--eval_model_dir", str(checkpoint), "--eval_episode", str(checkpoint_episode)]
        environment = os.environ | {
            "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1", "MALLOC_ARENA_MAX": "2",
        }
        log = directory / "run.log"
        self.event(f"START {label}")
        with log.open("w") as handle:
            proc = subprocess.run(
                command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, env=environment
            )
        if proc.returncode:
            raise RuntimeError(f"{label} exited {proc.returncode}; inspect {log}")
        if training:
            count = len(list((artifact / "model").glob(f"{self.episodes}_*.pt")))
            expected = 1 if agent == "colight" else 119
            if count != expected:
                raise RuntimeError(f"{label}: expected {expected} final checkpoints, got {count}")
            if self.confirmation:
                for episode in self.milestones:
                    if len(list((artifact / "model").glob(f"{episode}_*.pt"))) != expected:
                        raise RuntimeError(f"{label}: checkpoint {episode} is incomplete")
            row = {"checkpoint_dir": str(artifact / "model"), "checkpoint_count": count}
        else:
            match = METRICS.search(log.read_text())
            if not match:
                raise RuntimeError(f"{label} has no final traffic metrics in {log}")
            travel, queue, delay = map(float, match.groups()[:3])
            throughput, completed, eligible = map(int, match.groups()[3:])
            if completed != throughput or eligible <= 0 or not 0 <= completed <= eligible:
                raise RuntimeError(f"{label}: inconsistent completion metrics in {log}")
            summary = json.loads((artifact / "traffic_summary.json").read_text())
            row = {
                "variant": name, "flow": flow, "simulator_seed": simulator_seed,
                "train_seed": self.train_seed if not rule else None,
                "checkpoint_episode": checkpoint_episode if not rule else None,
                "travel_time": travel, "queue": queue, "delay": delay,
                "throughput": throughput, "eligible_demand": eligible,
                "completion_pct": 100 * completed / eligible,
                "unfinished": eligible - completed,
                **summary, "log": str(log), "traffic_trace": str(artifact / "traffic_trace.npz"),
            }
        temporary = done.with_suffix(".tmp")
        temporary.write_text(json.dumps(row, indent=2) + "\n")
        temporary.replace(done)
        self.event(f"DONE {label}")
        return row

    def summarize(self, rows):
        def write_csv(name, records):
            with (self.output / name).open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=records[0])
                writer.writeheader()
                writer.writerows(records)

        write_csv("raw_runs.csv", rows)
        cells = {}
        for row in rows:
            key = row["variant"], row["flow"], row["checkpoint_episode"]
            cells.setdefault(key, []).append(row)
        summary = []
        for (variant, flow, episode), group in cells.items():
            if len({row["eligible_demand"] for row in group}) != 1:
                raise ValueError(f"Inconsistent eligible demand for {variant} / {flow}")
            cell = {"variant": variant, "flow": flow, "checkpoint_episode": episode,
                    "train_seed": group[0]["train_seed"], "evaluation_seeds": len(group)}
            for metric in ("completion_pct", "throughput", "unfinished", "travel_time", "queue",
                           "delay", "zero_discharge_fraction", "lanes_with_queued_red_over_120s"):
                values = [row[metric] for row in group if row[metric] is not None]
                cell[f"{metric}_mean"] = statistics.mean(values) if values else None
                cell[f"{metric}_sd"] = statistics.stdev(values) if len(values) > 1 else None
            summary.append(cell)
        write_csv("summary.csv", summary)

    def evaluate_queue_head(self, workers, candidate):
        demand = self.check_waiting_roadnet((*INDEPENDENT_DEV_FLOWS, *INDEPENDENT_TEST_FLOWS))
        self.event(f"{candidate[0]} experiment: train seed 42, training world seed 0")
        trained = self.run_job(candidate)
        waiting_baselines = WAITING_VARIANTS if candidate == INDEPENDENT_VARIANT else WAITING_VARIANTS[:1]
        checkpoints = [(candidate, Path(trained["checkpoint_dir"]), self.episodes)]
        checkpoints.extend((variant, self.artifact(COMM, f"{variant[0]}_train", WAITING_PILOT) / "model",
                            200) for variant in waiting_baselines)
        if candidate == INDEPENDENT_VARIANT:
            graph_checkpoint = (self.job_root / f"cityflow_{GRAPH_V3}"
                                / "cityflow_xuancheng_graph_lane_max_equivariant_v3_h20"
                                / "xuancheng_graph_lane_max_reward_equivariant_v3_0403h20_seed0_200/model")
            checkpoints.append((GRAPH_V3_VARIANT, graph_checkpoint, 200))
        manifest = {"gates": INDEPENDENT_GATES, "held_out_flows": list(INDEPENDENT_TEST_FLOWS),
                    "world_seeds": list(range(5)), "checkpoints": {}}
        for variant, directory, episode in checkpoints:
            digest = hashlib.sha256()
            for rank in range(119):
                weights = directory / f"{episode}_{rank}.pt"
                digest.update(hashlib.sha256(weights.read_bytes()).digest())
            manifest["checkpoints"][variant[0]] = {
                "episode": episode, "directory": str(directory), "weights_sha256_by_rank": digest.hexdigest(),
            }
        lock = self.output / "evaluation_lock.json"
        if lock.exists():
            if json.loads(lock.read_text()) != manifest:
                raise ValueError("Evaluation lock does not match checkpoints or gates")
        else:
            lock.write_text(json.dumps(manifest, indent=2) + "\n")
        seeds = (0,) if self.smoke else tuple(range(5))
        dev = INDEPENDENT_DEV_FLOWS[:1] if self.smoke else INDEPENDENT_DEV_FLOWS
        held_out = () if self.smoke else INDEPENDENT_TEST_FLOWS
        rows = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for stage, flows in (("development", dev), ("held-out", held_out)):
                if not flows:
                    continue
                self.event(f"START {stage}: {', '.join(flows)}")
                futures = [
                    pool.submit(self.run_job, variant, flow, seed, checkpoint_episode=episode,
                                checkpoint_dir=directory)
                    for variant, directory, episode in checkpoints for flow in flows for seed in seeds
                ]
                for future in futures:
                    row = future.result()
                    if not self.smoke and row["eligible_demand"] != demand[row["flow"]]["demand"]:
                        raise ValueError(f"Demand mismatch in {row['log']}")
                    rows.append(row)
        self.summarize(rows)
        if held_out:
            self.summarize_queue_head_decision(rows, seeds, candidate[0])
        self.event(f"{candidate[0]} experiment complete: training=1 evaluations={len(rows)}")
        return 0

    def summarize_queue_head_decision(self, rows, seeds, candidate):
        baseline = WAITING_VARIANTS[0][0]
        values = {(r["variant"], r["flow"], r["simulator_seed"]): r["completion_pct"] for r in rows}
        paired = {
            flow: [values[candidate, flow, seed] - values[baseline, flow, seed] for seed in seeds]
            for flow in ("0403h20", *INDEPENDENT_TEST_FLOWS)
        }
        per_seed = [statistics.mean(paired[flow][i] for flow in INDEPENDENT_TEST_FLOWS)
                    for i in range(len(seeds))]
        mean = statistics.mean(per_seed)
        origin = statistics.mean(paired["0403h20"])
        wins = sum(delta > 0 for delta in per_seed)
        passed = (
            mean >= INDEPENDENT_GATES["held_out_min_delta_pp"]
            and wins >= INDEPENDENT_GATES["min_positive_seeds"]
            and origin >= -INDEPENDENT_GATES["origin_max_drop_pp"]
        )
        diagnostics = {}
        for variant in dict.fromkeys(r["variant"] for r in rows):
            diagnostics[variant] = {}
            for flow in INDEPENDENT_TEST_FLOWS:
                runs = [r for r in rows if r["variant"] == variant and r["flow"] == flow]
                data = {}
                conditions = ("open_urgent", "full_urgent")
                if candidate == WAIT_TAIL_VARIANT[0]:
                    conditions += ("waiting_at_least_180s",)
                    scores = sum(r["queue_head_nonzero_phase_samples"] for r in runs)
                    tail = sum(r["queue_head_wait_tail_phase_samples"] for r in runs)
                    data["wait_over_120s_fraction_of_nonzero_phase_samples"] = tail / scores if scores else None
                for condition in conditions:
                    requests = sum(r[f"{condition}_phase_requests"] for r in runs)
                    opportunities = sum(r[f"{condition}_phase_opportunities"] for r in runs)
                    data[f"{condition}_phase_request_rate"] = (
                        requests / opportunities if opportunities else None
                    )
                data["mean_long_queued_red_lanes"] = statistics.mean(
                    r["lanes_with_queued_red_over_120s"] for r in runs
                )
                diagnostics[variant][flow] = data
        report = {
            "candidate": candidate, "baseline": baseline,
            "delta_pp_by_flow_and_world_seed": {
                flow: dict(zip(seeds, values)) for flow, values in paired.items()
            },
            "held_out_delta_pp_by_world_seed": dict(zip(seeds, per_seed)),
            "held_out_mean_delta_pp": mean, "origin_mean_delta_pp": origin,
            "positive_world_seeds": wins, "passes_quality_gate": passed,
            "retained_model": candidate if passed else baseline,
            "held_out_phase_diagnostics": diagnostics,
        }
        (self.output / "decision.json").write_text(json.dumps(report, indent=2) + "\n")

    def evaluate_waiting(self, workers):
        demand = self.check_waiting_roadnet()
        tags = (None if self.smoke else SEED42_PILOT, None, None)
        variants = (WAITING_BASELINE, *WAITING_VARIANTS)
        trains = variants if self.smoke else WAITING_VARIANTS
        seeds = (0,) if self.smoke else tuple(range(5))
        dev = WAITING_DEV_FLOWS[:1] if self.smoke else WAITING_DEV_FLOWS
        held_out = () if self.smoke else WAITING_TEST_FLOWS
        if not self.smoke:
            checkpoint = self.artifact(COMM, f"{WAITING_BASELINE[0]}_train", SEED42_PILOT) / "model"
            if len(list(checkpoint.glob("200_*.pt"))) != 119:
                raise ValueError(f"Incomplete baseline checkpoint: {checkpoint}")
        self.event(f"Waiting experiment episodes={self.episodes} train_seed=42 train_world_seed=0")
        results = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for future in [pool.submit(self.run_job, variant) for variant in trains]:
                future.result()
            for flows in (dev, held_out):
                futures = [
                    pool.submit(self.run_job, variant, flow, seed, checkpoint_tag=tag)
                    for variant, tag in zip(variants, tags) for flow in flows for seed in seeds
                ]
                for future in futures:
                    row = future.result()
                    if not self.smoke and row["eligible_demand"] != demand[row["flow"]]["demand"]:
                        raise ValueError(f"Demand mismatch in {row['log']}")
                    results.append(row)
        self.summarize(results)
        if held_out:
            self.summarize_waiting_decision(results, seeds)
        self.event(f"Waiting experiment complete: training={len(trains)} evaluations={len(results)}")
        return 0

    def summarize_waiting_decision(self, rows, seeds):
        completion = {(r["variant"], r["flow"], r["simulator_seed"]): r["completion_pct"]
                      for r in rows}
        overdue = {(r["variant"], r["flow"], r["simulator_seed"]):
                   r["queue_head_overdue_releasable_samples"] for r in rows}
        baseline, wait_only, with_space = (WAITING_BASELINE[0], *(v[0] for v in WAITING_VARIANTS))

        def paired(a, b, flows):
            return [statistics.mean(completion[a, flow, seed] - completion[b, flow, seed]
                                    for flow in flows) for seed in seeds]

        report = {}
        for variant in (wait_only, with_space):
            held_out = paired(variant, baseline, WAITING_TEST_FLOWS)
            origin = statistics.mean(paired(variant, baseline, ("0403h20",)))
            wins = sum(delta > 0 for delta in held_out)
            mean = statistics.mean(held_out)
            report[variant] = {
                "held_out_delta_pp_by_world_seed": dict(zip(seeds, held_out)),
                "held_out_mean_delta_pp": mean,
                "origin_mean_delta_pp": origin,
                "positive_world_seeds": wins,
                "passes_quality_gate": mean >= 2 and wins >= 4 and origin >= -1,
            }
        extra = statistics.mean(paired(with_space, wait_only, WAITING_TEST_FLOWS))
        overdue_delta = sum(overdue[with_space, flow, seed] - overdue[wait_only, flow, seed]
                            for flow in WAITING_TEST_FLOWS for seed in seeds)
        report["space_vs_wait_only"] = {
            "held_out_mean_delta_pp": extra,
            "overdue_releasable_sample_count_delta": overdue_delta,
            "supports_retaining_space": (
                report[with_space]["passes_quality_gate"] and extra > 0 and overdue_delta < 0
            ),
        }
        (self.output / "decision.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New batch directory")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--confirmation", action="store_true", help="Only rerun the paired single/all-flow baselines")
    parser.add_argument("--waiting-experiment", action="store_true",
                        help="Train the two queue-head features and compare to seed-42 h20")
    queue_head = parser.add_mutually_exclusive_group()
    queue_head.add_argument("--independent-space-experiment", action="store_true",
                            help="Train independent queue-head space and compare four h20 policies")
    queue_head.add_argument("--waiting-tail-experiment", action="store_true",
                            help="Train the extra 120–240s waiting channel and compare to wait-only")
    parser.add_argument("--train-seed", type=int, default=42)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="One 60-second train/eval cycle per variant")
    mode.add_argument("--diagnostics-only", action="store_true",
                      help="Evaluate existing h20 checkpoints and rule baselines on controlled demand")
    mode.add_argument("--reuse-seed42-pilot", action="store_true",
                      help="Evaluate the original seed-42 checkpoints on the two new held-out peaks")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.confirmation and args.diagnostics_only:
        parser.error("--confirmation and --diagnostics-only cannot be combined")
    if args.waiting_experiment and (args.confirmation or args.diagnostics_only
                                    or args.reuse_seed42_pilot or args.train_seed != 42):
        parser.error("--waiting-experiment requires seed 42 and its own batch")
    queue_head_experiment = args.independent_space_experiment or args.waiting_tail_experiment
    if queue_head_experiment and (args.waiting_experiment or args.confirmation
            or args.diagnostics_only or args.reuse_seed42_pilot or args.train_seed != 42):
        parser.error("The queue-head experiment requires seed 42 and its own batch")
    if args.reuse_seed42_pilot and args.train_seed != 42:
        parser.error("--reuse-seed42-pilot requires train seed 42")
    pilot = Pilot(output, args.smoke, args.confirmation, args.train_seed, args.waiting_experiment,
                  queue_head_experiment)
    pilot.check_inputs()
    if args.independent_space_experiment:
        return pilot.evaluate_queue_head(args.workers, INDEPENDENT_VARIANT)
    if args.waiting_tail_experiment:
        return pilot.evaluate_queue_head(args.workers, WAIT_TAIL_VARIANT)
    if args.waiting_experiment:
        return pilot.evaluate_waiting(args.workers)
    if args.reuse_seed42_pilot:
        tasks = [(variant, flow, seed) for variant in CONFIRM_VARIANTS
                 for flow in CONFIRM_FLOWS[-2:] for seed in (0, 1, 2)]
        for flow in CONFIRM_FLOWS[-2:]:
            if not (ROOT / "data" / flow_file(flow)).is_file():
                raise FileNotFoundError(flow_file(flow))
        for variant in CONFIRM_VARIANTS:
            checkpoint = pilot.artifact(variant[1], f"{variant[0]}_train", SEED42_PILOT) / "model"
            if len(list(checkpoint.glob("200_*.pt"))) != 119:
                raise ValueError(f"Incomplete checkpoint: {checkpoint}")
        with ThreadPoolExecutor(max_workers=args.workers) as workers:
            futures = [workers.submit(pilot.run_job, *task, checkpoint_tag=SEED42_PILOT)
                       for task in tasks]
            rows = [future.result() for future in futures]
        pilot.summarize(rows)
        pilot.event(f"Seed-42 held-out evaluations={len(rows)}/{len(tasks)}")
        return 0
    if args.diagnostics_only:
        pilot.prepare_diagnostic_flows()
        variants = (*RULES, *((name, agent, "h20", None)
                              for name, (agent, _) in HISTORICAL.items()))
        flows = ("0403h07", "0403h20", *pilot.diagnostic_flows)
        with ThreadPoolExecutor(max_workers=args.workers) as workers:
            futures = [workers.submit(pilot.run_job, variant, flow, 0)
                       for variant in variants for flow in flows]
            for future in futures:
                if future.exception():
                    pilot.event(f"FAILED evaluation: {future.exception()}")
            rows = [future.result() for future in futures if future.exception() is None]
        if rows:
            pilot.summarize(rows)
        pilot.event(f"Diagnostic evaluations={len(rows)}/{len(futures)}")
        return int(len(rows) != len(futures))
    pilot.event(f"Batch start episodes={pilot.episodes} train_seed={pilot.train_seed}")
    variants = CONFIRM_VARIANTS if args.confirmation else VARIANTS
    flows = CONFIRM_FLOWS if args.confirmation else TEST_FLOWS
    if args.smoke:
        flows = flows[:1]
    rules = () if args.confirmation else RULES
    seeds = (0,) if args.smoke else (0, 1, 2)
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        trains = {variant[0]: workers.submit(pilot.run_job, variant) for variant in variants}
        for name, future in trains.items():
            try:
                future.result()
            except Exception as error:
                pilot.event(f"FAILED {name}: {error}")
        completed = [v for v in variants if trains[v[0]].exception() is None]
        evals = [
            workers.submit(pilot.run_job, variant, flow, seed)
            for variant in (*completed, *rules) for flow in flows for seed in seeds
        ]
        validation_flows = VALIDATION_FLOWS[:1] if args.smoke else VALIDATION_FLOWS
        if args.confirmation:
            evals.extend(
                workers.submit(pilot.run_job, variant, flow, 0, episode)
                for variant in completed for flow in validation_flows
                for episode in (*pilot.milestones, pilot.episodes)
            )
        rows = []
        for future in evals:
            try:
                rows.append(future.result())
            except Exception as error:
                pilot.event(f"FAILED evaluation: {error}")
    if rows:
        pilot.summarize(rows)
    expected = (len(variants) + len(rules)) * len(flows) * len(seeds)
    if args.confirmation:
        expected += len(variants) * len(validation_flows) * (len(pilot.milestones) + 1)
    pilot.event(f"Batch end training={len(completed)}/{len(variants)} evaluations={len(rows)}/{expected}")
    return int(len(rows) != expected)


if __name__ == "__main__":
    sys.exit(main())
