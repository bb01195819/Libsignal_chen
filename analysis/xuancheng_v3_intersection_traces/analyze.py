"""Rebuild the paired junction readout from the frozen multiflow evaluation."""
import csv
import json
from pathlib import Path
from collections import Counter
from html import escape
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
BATCH = ROOT / "data/output_data/tsc/batch/xuancheng_graph_v3_multiflow_local_seed42_20261125"
FLOWS = ["0402h08", "0407h09"]
MODELS = ["graph_v3_h20", "graph_v3_24h"]
raw = list(csv.DictReader((BATCH / "raw_runs.csv").open()))
files = {(r["flow"], int(r["simulator_seed"]), r["variant"]):
         ROOT / r["traffic_trace"].removeprefix("/DaRL/LibSignal/") for r in raw}
net = json.loads((ROOT / "data/raw_data/xuancheng/roadnet_xuancheng250319_signal_legal_v2.json").read_text())
roads = {r["id"]: r for r in net["roads"]}
nodes = {i["id"]: i for i in net["intersections"]}
def write(name, rows):
    with (OUT / name).open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def road(lane):
    return lane.rsplit("_", 1)[0]

def periods(node):
    return node["trafficLight"]["lightphases"]

def movements(node, phase):
    links = node["roadLinks"]
    return {(links[j]["startRoad"], links[j]["endRoad"]) for j in periods(node)[phase]["availableRoadLinks"]}

with np.load(next(iter(files.values()))) as z:
    ids, lanes, links = z["intersections"], z["lanes"], z["crossing_lane_links"]
lane_roads = np.array([road(x) for x in lanes])
indices = [np.flatnonzero(np.isin(lane_roads, [r for r in nodes[i]["roads"] if roads[r]["endIntersection"] == i])) for i in ids]
queue = {}
global_rows = []
network = {}
for f in FLOWS:
    for s in range(5):
        for m in MODELS:
            key = f,s,m
            with np.load(files[key]) as z:
                assert np.array_equal(ids,z["intersections"]) and np.array_equal(lanes,z["lanes"]) and np.array_equal(links,z["crossing_lane_links"])
                w = z["waiting"][:-1]
                c = z["lane_link_crossings_by_interval"]
                queue[key] = np.stack([w[:,idx].sum(axis=1) for idx in indices], axis=1)
                network[key] = np.stack([w.sum(axis=1).reshape(12,30).mean(axis=1), c.sum(axis=1).reshape(12,30).sum(axis=1)])
                for b,(q,x) in enumerate(network[key].T):
                    global_rows.append(dict(flow=f,seed=s,model=m,start_min=b*5,mean_queued=q,crossings=int(x)))
write("network_bins.csv",global_rows)
fig,axes=plt.subplots(2,2,figsize=(11,6.8),sharex=True)
onsets={}
for col,f in enumerate(FLOWS):
    arr=np.array([[network[f,s,m] for s in range(5)] for m in MODELS])
    avg=arr.mean(axis=1)
    gap=avg[0,0]-avg[1,0]
    delta=np.diff(np.r_[0,gap])
    onset=next((b for b in range(1,12) if delta[b]*delta[b-1]>0 and gap[b]*gap[b-1]>0 and abs(gap[b])>abs(gap[b-1])>abs(0 if b==1 else gap[b-2])),None)
    onsets[f]=None if onset is None else (onset+1)*5
    for j,ax in enumerate(axes[:,col]):
        for k,label in enumerate(["h20","24-hour"]):
            ax.plot(np.arange(2.5,60,5),avg[k,j],marker=["o","s"][k],label=label)
        if j==0 and onset is not None:
            ax.axvline(onsets[f],ls=":",color="gray",label="2-bin gap growth confirmed")
        ax.set_ylabel(["Mean queued vehicles","Junction crossings / 5 min"][j])
        ax.set_title(f)
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
        ax.set_xlabel("Simulation time (min)")
fig.tight_layout()
fig.savefig(OUT/"network.png",dpi=170)
plt.close(fig)

f=FLOWS[0]
def totals(f,m):
    return np.array([queue[f,s,m].sum(axis=0)*10 for s in range(5)])
base,full=[totals(f,m) for m in MODELS]
diff=(base-full).mean(axis=0)
rank=sorted(range(len(ids)), key=lambda i:(-base.mean(axis=0)[i],ids[i]))
hot=int(np.argmax(diff))
control=min((i for i in rank[:int(np.ceil(len(ids)/4))] if i!=hot),key=lambda i:(abs(diff[i]),ids[i]))
write("selection.csv",[dict(junction=i,h20_mean_vehicle_seconds=b,full_mean_vehicle_seconds=a,reduction=d) for i,b,a,d in zip(ids,base.mean(axis=0),full.mean(axis=0),diff)])
ss=(base-full)[:,hot]
seed=int(np.argmin(abs(ss-np.median(ss))))
gap=queue[f,seed,MODELS[0]][:,hot]-queue[f,seed,MODELS[1]][:,hot]
sign=np.sign(gap)
anchor=next((t for t in range(358) if sign[t]!=0 and sign[t]==sign[t+1]==sign[t+2]),int(np.argmax(abs(gap))))
start=int(np.clip(anchor-6,0,330))
detail=[]
diagnostics=[]
html=[]
for idx in (hot,control):
    id=ids[idx]
    node=nodes[id]
    ins=sorted(r for r in node["roads"] if roads[r]["endIntersection"]==id)
    outs=sorted(r for r in node["roads"] if roads[r]["startIntersection"]==id)
    alias={r:f"I{j+1}" for j,r in enumerate(ins)} | {r:f"O{j+1}" for j,r in enumerate(outs)}
    pairs=[(r["startRoad"],r["endRoad"]) for r in node["roadLinks"]]
    pairs=sorted(set(pairs))
    pairs_idx=[[j for j,(a,b) in enumerate(links) if (road(a),road(b))==pair] for pair in pairs]
    phases={p:movements(node,p) for p in range(len(periods(node)))}
    def move(pair):
        return alias[pair[0]]+"→"+alias[pair[1]]
    def phase_label(p):
        return f"P{p} "+("、".join(move(x) for x in sorted(phases[p])) if p else "轉換期")
    # Road geometry shows heading at the junction. Offset each direction on parallel arms.
    fig,ax=plt.subplots(figsize=(5.8,5))
    for r in ins+outs:
        inbound=r in ins
        pts=roads[r]["points"]
        ordered=list(reversed(pts)) if inbound else pts
        origin=np.array(list(map(ordered[0].get,["x","y"])))
        for point in ordered[1:]:
            v=np.array([point["x"],point["y"]])-origin
            if np.linalg.norm(v)>0: break
        v=v/np.linalg.norm(v)
        offset=np.array([-v[1],v[0]])*(.08 if inbound else -.08)
        a,b=(v*.85+offset,v*.12+offset) if inbound else (v*.12+offset,v*.85+offset)
        ax.annotate("",xy=b,xytext=a,arrowprops=dict(arrowstyle="->",color="steelblue" if inbound else "darkorange",lw=2))
        ax.text(*(v*(1.05 if inbound else .73)+offset),alias[r],ha="center")
    ax.set(xlim=(-1.3,1.3),ylim=(-1.3,1.3),aspect="equal",title=f"{id}   |   North up")
    ax.axis("off"); fig.savefig(OUT/f"{id}.png",dpi=150); plt.close(fig)
    html.append(f"<h2>路口 {id}</h2><img width='360' src='{id}.png'><p>"+escape("　".join(f"{a} = {r}" for r,a in alias.items()))+"</p><p>"+escape(" ｜ ".join(phase_label(p) for p in phases if p))+"</p>")
    for f in FLOWS:
        for s in range(5):
            states=[]
            for m in MODELS:
                with np.load(files[f,s,m]) as z:
                    w=z["waiting"]
                    qs=np.stack([w[:,lane_roads==r].sum(axis=1) for r in ins],axis=1)
                    act=z["actual_phase_id_by_second"][:,idx].reshape(360,10)
                    req=z["requested_phase_id_by_interval"][:,idx]
                    x=z["lane_link_crossings_by_interval"]
                    xs=np.stack([x[:,j].sum(axis=1) for j in pairs_idx],axis=1)
                    greens=np.stack([np.isin(act,[p for p in phases if p and pair in phases[p]]).sum(axis=1) for pair in pairs],axis=1)
                states.append((qs,act,req,xs,greens))
            q0,a0,r0,x0,g0=states[0]; q1,a1,r1,x1,g1=states[1]
            different=np.flatnonzero(r0!=r1)
            first=int(different[0]) if len(different) else 360
            # Comparable green opportunity: same movement, both fully green for all 10s.
            both=(g0==10)&(g1==10)
            # First shared queue build-up per incoming road, then first green and discharge.
            timing=[]
            for j,r in enumerate(ins):
                rises=np.flatnonzero((np.diff(q0[:,j])>0)&(np.diff(q1[:,j])>0))+1
                if not len(rises): continue
                t=rises[0]; cols=[k for k,pair in enumerate(pairs) if pair[0]==r]
                if not cols or t>=360: continue
                starts=[]
                for g in (g0,g1):
                    active=np.flatnonzero(g[t:,cols].max(axis=1)>0)
                    starts.append(t+active[0] if len(active) else 360)
                h,d=starts
                if d+2<360:
                    timing.append(d<h and (x1[d:d+2,cols].sum(axis=1)>0).all() and q1[d+2,j]<q1[t,j] and q1[d+2,j]<q0[d+2,j])
            diagnostics.append(dict(flow=f,seed=s,junction=id,queue_reduction=int((q0[:-1]-q1[:-1]).sum()*10),extra_crossings=int((x1-x0).sum()),h20_transition_seconds=int((a0==0).sum()),full_transition_seconds=int((a1==0).sum()),first_different_request_s=first*10 if first<360 else "",prior_queue_difference=bool((q0[:first]!=q1[:first]).any()),equal_green_extra=int((x1-x0)[both].sum()),equal_green_samples=int(both.sum()),early_service_supported=bool(any(timing))))
            if s!=seed: continue
            html.append(f"<h3>{f} · world seed {s}</h3><table><tr><th>秒</th><th>h20</th><th>全天</th></tr>")
            for t in range(start,start+30):
                cells=[]
                for m,(q,a,req,x,g) in zip(MODELS,states):
                    queued="、".join(f"{alias[r]} {int(n)}" for r,n in zip(ins,q[t]) if n) or "0"
                    lights="、".join(f"P{p} {n}秒" for p,n in sorted(Counter(a[t]).items()))
                    passed="、".join(f"{move(pair)} {int(n)}" for pair,n in zip(pairs,x[t]) if n) or "0"
                    detail.append(dict(flow=f,seed=s,junction=id,second=t*10,model=m,queued_by_approach=queued,requested=phase_label(req[t]),actual_seconds=lights,crossings=passed))
                    cells.append(f"排隊 {queued}<br>要求 P{req[t]} ｜ 實際 {lights}<br>通過 {passed}")
                html.append(f"<tr><td>{t*10}–{t*10+10}</td><td>{cells[0]}</td><td>{cells[1]}</td></tr>")
            html.append("</table>")
write("junction_seed_diagnostics.csv",diagnostics)
write("intervals.csv",detail)
(OUT/"intervals.html").write_text("<!doctype html><meta charset=utf-8><title>宣城路口逐步紀錄</title><style>body{font:16px sans-serif;max-width:1080px;margin:auto}td,th{padding:8px;border-bottom:1px solid #aaa;text-align:left}table{width:100%}</style><h1>兩模型在同一時段的號誌與通行</h1><p>P0 為相位轉換期間。通行為該十秒觀察到的車道連結穿越。</p>"+"".join(html))
print(ids[hot],ids[control],seed,anchor*10,start*10,onsets)
