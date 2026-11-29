"""Compare sustained unserved queues using the existing feature-pilot traces."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BASE = "comm_all_existing"
VARIANTS = (BASE, "comm_all_recent", "comm_all_space", "comm_all_both")


def read_trace(record):
    relative = record["traffic_trace"].split("/data/output_data/", 1)[1]
    with np.load(ROOT / "data/output_data" / relative) as archive:
        return {key: archive[key] for key in archive.files}


def lane_stats(trace):
    waiting = trace["waiting"]
    green, _ = trace["interval_green_seconds_and_crossings"].transpose(1, 0, 2)
    assert len(waiting) == len(green) + 1
    # A queue is observed on both boundaries and never recorded as green while
    # queued in the interval. The trace cannot exclude brief in-between clears.
    unserved = (waiting[:-1] > 0) & (waiting[1:] > 0) & (green == 0)
    starts = trace["phase_input_lanes"]
    mask = trace["phase_input_mask"]
    lanes = np.unique(starts[mask])
    owners = {}
    phase_rows = np.repeat(np.arange(len(starts)), mask.sum(axis=1))
    owners_by_phase = np.repeat(trace["intersections"], np.diff(trace["phase_offsets"]))
    for lane, phase in zip(starts[mask], phase_rows):
        owner = owners.setdefault(lane, owners_by_phase[phase])
        if owner != owners_by_phase[phase]:
            raise ValueError("Incoming lane belongs to multiple intersections")
    headroom = np.zeros((len(trace["lanes"]), len(green)), dtype=np.float32)
    # Best minimum space over all green phases that could serve the input.
    # A positive value is conservative: every output lane for that phase has it.
    np.maximum.at(headroom, starts[mask], trace["phase_features"][:-1, phase_rows, 3].T)
    streak = np.zeros(len(trace["lanes"]), dtype=np.int32)
    longest = streak.copy()
    persistent = np.zeros_like(unserved)
    for index, flags in enumerate(unserved):
        streak = np.where(flags, streak + 1, 0)
        np.maximum(longest, streak, out=longest)
        persistent[index] = streak >= 12
    return lanes, owners, longest * 10, persistent, headroom.T


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--flow", default="0407h07")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.runs.open() as source:
        records = [row for row in csv.DictReader(source) if row["flow"] == args.flow
                   and row["variant"] in VARIANTS]
    assert len(records) == 12
    summaries = []
    changes = []
    stats = defaultdict(dict)
    for record in records:
        trace = read_trace(record)
        variant, seed = record["variant"], int(record["simulator_seed"])
        lanes, owners, longest, persistent, space = lane_stats(trace)
        persistent = persistent[:, lanes]
        space = space[:, lanes]
        samples = space[persistent]
        summaries.append({
            "variant": variant, "simulator_seed": seed,
            "lanes_with_120s_unserved_proxy": int((longest[lanes] >= 120).sum()),
            "unserved_intervals_after_120s": len(samples),
            "with_phase_minimum_space_at_least_10pct": int((samples >= .10).sum()),
            "with_phase_minimum_space_at_least_20pct": int((samples >= .20).sum()),
            "with_phase_minimum_space_at_least_30pct": int((samples >= .30).sum()),
        })
        stats[seed][variant] = (trace["lanes"], lanes, owners, longest)
    recurrent = Counter()
    for seed, results in sorted(stats.items()):
        lane_names, lanes, owners, base = results[BASE]
        for variant in VARIANTS[1:]:
            other_names, _, _, other = results[variant]
            if not np.array_equal(lane_names, other_names):
                raise ValueError("Lane mappings differ between paired traces")
            affected = lanes[(other[lanes] >= 120) & (other[lanes] - base[lanes] >= 60)]
            recurrent.update((variant, str(owners[lane])) for lane in affected)
            for lane in affected:
                changes.append({
                    "variant": variant, "simulator_seed": seed, "intersection": owners[lane],
                    "lane": lane_names[lane], "baseline_seconds": int(base[lane]),
                    "variant_seconds": int(other[lane]), "delta_seconds": int(other[lane] - base[lane]),
                })
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("trace_summary.csv", summaries), ("waiting_regressions.csv", changes)):
        with (args.output / name).open("w", newline="") as handle:
            if rows:
                writer = csv.DictWriter(handle, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
    print(json.dumps({"flow": args.flow, "summary": summaries,
                      "top_intersections_by_lane_seed_count": recurrent.most_common(12)}, indent=2))


if __name__ == "__main__":
    main()
