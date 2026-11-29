"""Paired lane-service and movement readout from frozen Xuancheng traces."""
import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np

from run_xuancheng_balanced_replay import csv_rows, ROOT, FULL, BALANCED

SOURCE = ROOT / "data/output_data/tsc/batch/xuancheng_balanced_replay_seed42_20261128"
CASES = ("0406h16", "0403h07")
NET = ROOT / "data/raw_data/xuancheng/roadnet_xuancheng250319_signal_legal_v2.json"


def lane_sets(z):
    lanes, mask, offsets = (z[k] for k in ("phase_input_lanes", "phase_input_mask", "phase_offsets"))
    return [np.unique(lanes[a:b][mask[a:b]]) for a,b in zip(offsets, offsets[1:])]


def junction_metrics(row):
    with np.load(row["traffic_trace"]) as z:
        service = z["interval_green_seconds_and_crossings"]
        waiting = z["waiting"][:-1]
        result = []
        for j, ix in zip(z["intersections"], lane_sets(z)):
            eligible = service[:,0,ix] >= 3
            crossings = service[:,1,ix]
            opp = int(eligible.sum())
            zero = int((eligible & (crossings == 0)).sum())
            result.append(dict(variant=row["variant"], flow=row["flow"], seed=row["simulator_seed"],
                               junction=str(j), opportunities=opp, zero=zero,
                               zero_fraction=zero/opp if opp else None, crossings=int(crossings.sum()),
                               queue_vehicle_seconds=int(waiting[:,ix].sum())*10))
        return result


def movement_bins(row, selected, nodes):
    bins = []
    with np.load(row["traffic_trace"]) as z:
        ids, lanes = list(z["intersections"]), list(z["lanes"])
        road = lambda lane: lane.rsplit("_", 1)[0]
        pairs = [(road(a), road(b)) for a,b in z["crossing_lane_links"]]
        crosses = z["lane_link_crossings_by_interval"]
        waiting, phases = z["waiting"], z["actual_phase_id_by_second"]
        offsets, candidates, features = (z[k] for k in ("phase_offsets","candidate_phase_ids","phase_features"))
        for j in selected:
            idx = ids.index(j)
            node = nodes[j]
            links = [(r["startRoad"],r["endRoad"]) for r in node["roadLinks"]]
            for pair in sorted(set(links)):
                legal = [p for p, phase in enumerate(node["trafficLight"]["lightphases"])
                         if p and any(links[k] == pair for k in phase["availableRoadLinks"])]
                if not legal:
                    continue
                cols = [k for k in range(offsets[idx],offsets[idx+1]) if candidates[k] in legal]
                green = np.isin(phases[:,idx],legal)
                passed = crosses[:,[k for k,p in enumerate(pairs) if p == pair]].sum(axis=1)
                queued = waiting[:,[k for k,lane in enumerate(lanes) if road(lane)==pair[0]]].sum(axis=1)
                for t in range(0,len(passed),30):
                    end = min(t+30,len(passed))
                    bins.append(dict(flow=row["flow"],variant=row["variant"],seed=row["simulator_seed"],
                                     junction=j,from_road=pair[0],to_road=pair[1],start_second=t*10,
                                     actual_green_seconds=int(green[t*10:end*10].sum()),
                                     crossings=int(passed[t:end].sum()),queue_start=int(queued[t]),
                                     queue_end=int(queued[end]),approach_queue_vehicle_seconds=int(queued[t:end].sum())*10,
                                     mean_serving_phase_downstream_space=float(features[t:end,cols,4].mean())))
    return bins


def diagnose(out, rows, new_name, selected=None):
    metrics = [m for row in rows for m in junction_metrics(row)]
    csv_rows(out/"junction_metrics.csv",metrics)
    by_key = {(r["flow"],r["seed"],r["variant"],r["junction"]):r for r in metrics}
    pairs = []
    for r in metrics:
        if r["variant"] != FULL[0]:
            continue
        f,s,j = r["flow"],r["seed"],r["junction"]
        n = by_key[f,s,new_name,j]
        d = {k:n[k]-r[k] if None not in (n[k],r[k]) else None
             for k in ("opportunities","zero","zero_fraction","crossings","queue_vehicle_seconds")}
        pairs.append(dict(flow=f,seed=s,junction=j,**d))
    csv_rows(out/"junction_paired_deltas.csv",pairs)
    summary = []
    for flow,j in sorted({(p["flow"],p["junction"]) for p in pairs}):
        group = [p for p in pairs if (p["flow"],p["junction"])==(flow,j)]
        item = dict(flow=flow,junction=j)
        for k in ("queue_vehicle_seconds","zero_fraction","crossings","opportunities"):
            vals = [p[k] for p in group if p[k] is not None]
            item.update({k+"_mean_delta":mean(vals) if vals else None,k+"_increased":sum(x>0 for x in vals),
                         k+"_decreased":sum(x<0 for x in vals),k+"_paired_seeds":len(vals)})
        summary.append(item)
    csv_rows(out/"junction_seed_summary.csv",summary)
    if selected is None:
        ranked = sorted((r for r in summary if r["flow"] == CASES[0]),
                        key=lambda r:(-r["queue_vehicle_seconds_mean_delta"],r["junction"]))
        selected = [r["junction"] for r in ranked[:3]]
    nodes = {n["id"]:n for n in json.loads(NET.read_text())["intersections"]}
    csv_rows(out/"movement_bins.csv",[b for r in rows for b in movement_bins(r,selected,nodes)])
    (out/"selected.json").write_text(json.dumps(selected)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    rows = [json.loads((SOURCE/f"{m}_{f}_sim{s}"/"done.json").read_text())
            for m in (FULL[0],BALANCED[0]) for f in CASES for s in range(5)]
    diagnose(args.out,rows,BALANCED[0])
    print("Completed 20 paired-case traces",flush=True)
