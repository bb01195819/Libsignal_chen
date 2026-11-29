"""Train one hour-balanced Graph v3 and compare against the frozen 24-hour FIFO model."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np
import yaml

from run_xuancheng_feature_pilot import flow_file
from run_xuancheng_graph_v3_multiflow import (
    CONFIG, FULL, FULL_RUN, GRAPH_V3, Pilot, ROOT, WORKSPACE, checkpoint_files, write_json_once,
)

BALANCED = ("graph_v3_balanced", GRAPH_V3, "all", None)
OVERRIDE = {"graph_v3_flow_balanced_replay": True}
FLOWS = ("0403h20", "0403h07", "0401h04", "0401h08", "0406h16", "0407h17")
CASE = "0402h08"


def csv_rows(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report_completion(output, rows, flows, seeds):
    rates = {(r["variant"], r["flow"], r["simulator_seed"]): r["completion_pct"] for r in rows}
    models = [FULL[0], BALANCED[0]]
    pairs = []
    for f in flows:
        for s in seeds:
            a, b = [rates[m, f, s] for m in models]
            pairs.append(dict(flow=f, world_seed=s, fifo_pct=a, balanced_pct=b, delta_pp=b-a))
    csv_rows(output / "paired_completion.csv", pairs)

    def compare(selected):
        weakest = {}
        averages = {}
        low = {}
        for m in models:
            means = {f: mean(rates[m, f, s] for s in selected) for f in flows}
            weakest[m] = sorted(flows, key=means.get)[:2]
            averages[m] = mean(means.values())
            low[m] = mean(means[f] for f in weakest[m])
        return dict(bottom_flows=weakest, bottom_mean_pct=low, overall_pct=averages,
                    overall_delta_pp=averages[models[1]]-averages[models[0]],
                    bottom_delta_pp=low[models[1]]-low[models[0]])
    overall = compare(seeds)
    per_seed = {s: compare([s]) for s in seeds}
    deltas = {f: mean(r["delta_pp"] for r in pairs if r["flow"] == f) for f in flows}
    improved = sum(x["bottom_delta_pp"] > 0 for x in per_seed.values())
    result = dict(overall=overall, per_seed=per_seed, flow_delta_pp=deltas,
                  losses_over_2pp=[f for f in flows if deltas[f] < -2], improved_seeds=improved,
                  passes=(overall["overall_delta_pp"] >= -1 and overall["bottom_delta_pp"] >= 2
                          and improved >= 4) if len(seeds) == 5 else None)
    write_json_once(output / "completion_decision.json", result_as_json(result))


def result_as_json(value):
    return json.loads(json.dumps(value))


def junction_report(output, rows):
    roadnet = json.loads((ROOT / "data/raw_data/xuancheng/roadnet_xuancheng250319_signal_legal_v2.json").read_text())
    node = next(n for n in roadnet["intersections"] if n["id"] == "34180200000463")
    links = [(r["startRoad"], r["endRoad"]) for r in node["roadLinks"]]
    phases = node["trafficLight"]["lightphases"]
    i2 = sorted({a for a, b in links})[1]
    bins, totals = [], []
    for row in rows:
        with np.load(row["traffic_trace"]) as z:
            ids = list(z["intersections"])
            lane_roads = [lane.rsplit("_", 1)[0] for lane in z["lanes"]]
            queue = z["waiting"][:-1, np.array(lane_roads) == i2].sum(axis=1)
            act = z["actual_phase_id_by_second"][:, ids.index(node["id"])]
            crossings = z["lane_link_crossings_by_interval"]
            movements = [(a.rsplit("_", 1)[0], b.rsplit("_", 1)[0]) for a,b in z["crossing_lane_links"]]
            for pair in sorted(set(links)):
                green_ids = [p for p, phase in enumerate(phases) if p and
                             any(links[i] == pair for i in phase["availableRoadLinks"])]
                if not green_ids:
                    continue
                passed = crossings[:, [j for j, move in enumerate(movements) if move == pair]].sum(axis=1)
                green = np.isin(act, green_ids)
                base = dict(flow=row["flow"], variant=row["variant"], world_seed=row["simulator_seed"],
                            junction=node["id"], i2_road=i2, from_road=pair[0], to_road=pair[1])
                sums = Counter()
                for start in range(0, len(queue), 30):
                    block = slice(start, start+30)
                    metrics = dict(i2_queue_vehicle_seconds=int(queue[block].sum())*10,
                                   green_seconds=int(green[start*10:(start+30)*10].sum()),
                                   crossings=int(passed[block].sum()))
                    sums.update(metrics)
                    bins.append(dict(**base, start_second=start*10, **metrics))
                totals.append(dict(**base, **sums))
    csv_rows(output / "junction_bins.csv", bins)
    csv_rows(output / "junction_totals.csv", totals)


def coverage(pilot, schedule):
    path = pilot.artifact(GRAPH_V3, BALANCED[0]+"_train") / "control_diagnostics"
    rows = []
    for ep in range(pilot.episodes):
        agents = json.loads((path / f"train_{ep:03}.json").read_text())
        expected = schedule[:min(ep+1, 24)]
        if len(agents) != 119:
            raise ValueError(f"Missing agents in episode {ep}")
        for agent in agents:
            stored = agent["replay_stored"]
            if set(stored) != set(expected) or sum(stored.values()) != min(5000, (ep+1)*pilot.steps//10):
                raise ValueError(f"Unexpected replay occupancy in episode {ep}")
            if pilot.smoke and not all(agent["replay_drawn"][f] > 0 for f in expected):
                raise ValueError(f"Smoke batch missed a represented flow in episode {ep}")
        for hour, flow in enumerate(expected):
            rows.append(dict(episode=ep+1, hour=hour, represented_hours=len(expected),
                             stored_all_junctions=sum(a["replay_stored"][flow] for a in agents),
                             drawn_all_junctions=sum(a["replay_drawn"][flow] for a in agents)))
    csv_rows(pilot.output / "replay_coverage.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    pilot = Pilot(out, args.smoke, independent_space=True)
    if args.smoke:
        pilot.episodes = 2
    schedule = yaml.safe_load(CONFIG.read_text())["world"]["train_flow_files"]
    if schedule != [flow_file(f"0403h{h:02}") for h in range(24)]:
        raise ValueError("Baseline training schedule changed")
    full_dir = (WORKSPACE / "output_data/tsc" / f"cityflow_{GRAPH_V3}" /
                "cityflow_xuancheng_graph_lane_max_equivariant_v3_0403_24h" / FULL_RUN / "model")
    flows = FLOWS[:1] if args.smoke else FLOWS
    seeds = (0,) if args.smoke else tuple(range(5))
    demand = pilot.check_waiting_roadnet((*flows, CASE))
    write_json_once(out / "design.json", dict(schedule=schedule, model_seed=42, training_world_seed=0,
                    eval_flows=list(flows), case_flow=CASE, seeds=list(seeds), episodes=pilot.episodes,
                    steps=pilot.steps, mean_floor_pp=-1, bottom_two_gain_pp=2, minimum_improving_seeds=4))
    def lock(directory, ep):
        digest = hashlib.sha256()
        for path in checkpoint_files(directory, ep):
            digest.update(hashlib.sha256(path.read_bytes()).digest())
        return dict(directory=str(directory), episode=ep, sha256_by_rank=digest.hexdigest())
    baseline = lock(full_dir, 200)
    write_json_once(out / "baseline_lock.json", baseline)
    train = pilot.run_job(BALANCED, model_overrides=OVERRIDE, train_flow_files=schedule)
    coverage(pilot, schedule)
    new_dir = Path(train["checkpoint_dir"])
    write_json_once(out / "evaluation_lock.json", {FULL[0]: baseline, BALANCED[0]: lock(new_dir, pilot.episodes)})
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(pilot.run_job, v, flow, seed, checkpoint_episode=ep, checkpoint_dir=d)
                for v,d,ep in [(FULL, full_dir, 200), (BALANCED, new_dir, pilot.episodes)]
                for flow in (*flows, CASE) for seed in seeds]
        rows = [j.result() for j in jobs]
    if not args.smoke and any(r["eligible_demand"] != demand[r["flow"]]["demand"] for r in rows):
        raise ValueError("Unexpected completion denominator")
    primary = [r for r in rows if r["flow"] in flows]
    pilot.summarize(primary)
    report_completion(out, primary, flows, seeds)
    junction_report(out, [r for r in rows if r["flow"] == CASE])
    pilot.event("Balanced replay comparison complete")


if __name__ == "__main__":
    main()
