"""Train and evaluate event-enriched FIFO replay on the fixed Xuancheng protocol."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np
import yaml

from diagnose_xuancheng_zero_discharge import CASES, SOURCE, NET, diagnose, lane_sets
from run_xuancheng_balanced_replay import csv_rows
from run_xuancheng_feature_pilot import GRAPH_V3, Pilot, ROOT, flow_file
from run_xuancheng_graph_v3_multiflow import CONFIG, FULL, checkpoint_files, write_json_once

NEW = ("graph_v3_zero_discharge", GRAPH_V3, "all", None)
HOLD = ("0405h16","0406h17","0405h17")
SEEN = "0403h20"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def weight_hash(directory, episode):
    hashes = (bytes.fromhex(digest(f)) for f in checkpoint_files(directory, episode))
    return hashlib.sha256(b"".join(hashes)).hexdigest()


def verify_tags(pilot):
    fixed = pilot.run_job(("fixedtime","fixedtime",None,None), CASES[1],
                          model_overrides={"zero_discharge_replay":True})
    with np.load(fixed["traffic_trace"]) as z:
        service = z["interval_green_seconds_and_crossings"]
        zero = (service[:,0] >= 3) & (service[:,1] == 0)
        expected = np.stack([zero[:,ix].any(axis=1) for ix in lane_sets(z)],axis=1)
        np.testing.assert_array_equal(expected,z["zero_discharge_tags"])
        assert expected.any() and not expected.all()
        assert np.any(np.diff(z["actual_phase_id_by_second"],axis=0))
        write_json_once(pilot.output/"tag_check.json",dict(labels=int(expected.size),
                        positive=int(expected.sum()), matched=True))


def coverage(pilot):
    directory = pilot.artifact(GRAPH_V3,NEW[0]+"_train")/"control_diagnostics"
    records = []
    for ep in range(pilot.episodes):
        group = json.loads((directory/f"train_{ep:03}.json").read_text())
        if len(group)!=119:
            raise ValueError("Incomplete training coverage")
        size,events,drawn,positive,updates = [sum(a[k] for a in group) for k in
            ("replay_size","replay_events","replay_drawn","replay_events_drawn","replay_updates")]
        batch = 4 if pilot.smoke else 64
        if drawn != updates*batch or not 0 <= positive <= drawn or not 0 <= events <= size:
            raise ValueError("Invalid sampling counters")
        records.append(dict(episode=ep+1,stored=size,stored_events=events,stored_fraction=events/size,
                            sampled=drawn,sampled_events=positive,sampled_fraction=positive/drawn if drawn else None,
                            updates_all_junctions=updates))
    csv_rows(pilot.output/"sampling_coverage.csv",records)


def report(out, rows, seeds):
    index = {(r["variant"],r["flow"],r["simulator_seed"]):r for r in rows}
    pairs = []
    for flow in (*HOLD,*CASES,SEEN):
        for seed in seeds:
            a,b = [index[m,flow,seed] for m in (FULL[0],NEW[0])]
            with np.load(a["traffic_trace"]) as trace:
                base_crossings=int(trace["interval_green_seconds_and_crossings"][:,1].sum())
            with np.load(b["traffic_trace"]) as trace:
                new_crossings=int(trace["interval_green_seconds_and_crossings"][:,1].sum())
            pairs.append(dict(base_crossings=base_crossings,new_crossings=new_crossings,flow=flow,seed=seed,eligible=a["eligible_demand"],
                              base_pct=a["completion_pct"],new_pct=b["completion_pct"],
                              delta_pp=b["completion_pct"]-a["completion_pct"],
                              extra_trips=b["throughput"]-a["throughput"],
                              zero_fraction_delta=b["zero_discharge_fraction"]-a["zero_discharge_fraction"]
                              if None not in (a["zero_discharge_fraction"],b["zero_discharge_fraction"]) else None,
                              base_opportunities=a["queued_green_lane_intervals"],
                              new_opportunities=b["queued_green_lane_intervals"]))
    csv_rows(out/"paired_completion.csv",pairs)
    delta = {f:mean(r["delta_pp"] for r in pairs if r["flow"]==f) for f in (*HOLD,*CASES,SEEN)}
    seed_gain = [mean(r["delta_pp"] for r in pairs if r["flow"] in HOLD and r["seed"]==s) for s in seeds]
    passed = mean(seed_gain)>=2 and sum(x>0 for x in seed_gain)>=4 and delta[SEEN]>=-1
    write_json_once(out/"decision.json",dict(held_out_gain_pp=mean(seed_gain),paired_seed_gain_pp=seed_gain,
                    flow_deltas_pp=delta,loss_over_2pp=[f for f in delta if delta[f]<-2],
                    passed=passed if len(seeds)==5 else None))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    p=Pilot(out,args.smoke,independent_space=True)
    overrides={"zero_discharge_replay":True}
    if args.smoke:
        p.steps=180
        verify_tags(p)
        overrides["batch_size"]=4
    seeds=(0,) if args.smoke else tuple(range(5))
    flows=(*HOLD,*CASES,SEEN)
    schedule=yaml.safe_load(CONFIG.read_text())["world"]["train_flow_files"]
    if schedule!=[flow_file(f"0403h{h:02}") for h in range(24)]:
        raise ValueError("Schedule mismatch")
    if args.smoke:
        schedule=[flow_file(CASES[1])]
    demand=p.check_waiting_roadnet(flows)
    base=json.loads((SOURCE/"baseline_lock.json").read_text())
    baseline=Path(base["directory"])
    if weight_hash(baseline,200)!=base["sha256_by_rank"]:
        raise ValueError("Baseline checkpoint mismatch")
    write_json_once(out/"design.json",dict(held_out=list(HOLD),cases=list(CASES),guard=SEEN,
                    train_schedule=schedule,flow_hashes={f:digest(ROOT/"data"/f) for f in
                    sorted(set(schedule)|{flow_file(k) for k in flows})},roadnet_sha256=digest(NET),
                    training_world_seed=0,model_seed=42,eval_seeds=list(seeds),episodes=p.episodes,
                    steps=p.steps,baseline=base,batch=4 if args.smoke else 64,reserved_fraction=0.25,
                    queued_green_seconds_min=3,crossings=0,gain_pp=2,positive_seeds=4,guard_pp=-1))
    train=p.run_job(NEW,model_overrides=overrides,train_flow_files=schedule)
    coverage(p)
    directory=Path(train["checkpoint_dir"])
    write_json_once(out/"evaluation_lock.json",dict(baseline=base,new_directory=str(directory),
                    episode=p.episodes,new_sha256=weight_hash(directory,p.episodes)))
    late_pilot=p
    if args.smoke:
        # The first departure on 4/5 h17 is at 526 s.
        late_dir=out/"smoke_0405h17_600s"
        late_dir.mkdir(exist_ok=True)
        late_pilot=Pilot(late_dir,True,independent_space=True)
        late_pilot.tag=out.name+"_600s"
        late_pilot.steps=600
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs=[pool.submit((late_pilot if f=="0405h17" else p).run_job,v,f,s,checkpoint_dir=d,checkpoint_episode=ep)
              for v,d,ep in [(FULL,baseline,200),(NEW,directory,p.episodes)] for f in flows for s in seeds]
        rows=[j.result() for j in jobs]
    for r in rows:
        if not args.smoke and r["eligible_demand"]!=demand[r["flow"]]["demand"]:
            raise ValueError("Evaluation demand mismatch")
    p.summarize(rows)
    report(out,rows,seeds)
    # The formal junction choice is fixed by the previous 20 traces.
    selected=json.loads((out/"diagnosis/selected.json").read_text()) if not args.smoke else None
    diagnose(out,[r for r in rows if r["flow"] in CASES],NEW[0],selected)
    p.event("Zero-discharge replay comparison complete")


if __name__ == "__main__":
    main()
