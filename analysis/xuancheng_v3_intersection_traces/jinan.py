"""Static lane graph and phase-mask audit using the CityFlow roadnet."""
import csv
import json
from pathlib import Path
out=Path(__file__).resolve().parent
roadnet=json.loads((out.parents[1]/"data/raw_data/jinan3x4/roadnet_3_4.json").read_text())
roads={r["id"]:r for r in roadnet["roads"]}
records=[]
for node in roadnet["intersections"]:
    if node["virtual"]: continue
    assert "gt_virtual" not in node
    movements=[]
    for link in node["roadLinks"]:
        source,target=link["startRoad"],link["endRoad"]
        assert roads[source]["endIntersection"]==roads[target]["startIntersection"]==node["id"]
        pairs=set()
        for lane in link["laneLinks"]:
            a,b=lane["startLaneIndex"],lane["endLaneIndex"]
            assert 0<=a<len(roads[source]["lanes"]) and 0<=b<len(roads[target]["lanes"])
            pairs.add((f"{source}_{a}",f"{target}_{b}"))
        movements.append(pairs)
    physical=set.union(*movements)
    masks=[]
    for phase in node["trafficLight"]["lightphases"][1:]:
        masks.append(set().union(*(movements[i] for i in phase["availableRoadLinks"])))
    assert physical and masks and all(m and m<=physical for m in masks)
    records.append(dict(junction=node["id"],incoming=sorted({a for a,b in physical}),outgoing=sorted({b for a,b in physical}),physical_links=sorted(physical),phase_masks={i+1:sorted(m) for i,m in enumerate(masks)},unserved_links=sorted(physical-set.union(*masks))))
(out/"jinan_masks.json").write_text(json.dumps(records,indent=2))
with (out/"jinan.csv").open("w") as f:
    w=csv.writer(f);w.writerow(["junction","incoming_lanes","outgoing_lanes","lane_links","controllable_phases","unserved_links","weight_mapping"])
    for r in records:w.writerow([r["junction"],*[len(r[k]) for k in ("incoming","outgoing","physical_links","phase_masks","unserved_links")],"undetermined"])
print(len(records),[(len(r["physical_links"]),len(r["phase_masks"]),len(r["unserved_links"])) for r in records])
