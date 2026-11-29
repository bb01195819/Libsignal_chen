"""Read-only geometric replay audit; no simulator or model updates.

Reconstruct straight lane centerlines using CityFlow Road::initLanesPoints.
Lane attribution is geometric, not an engine lane-ID measurement. Exclude
lane-changing positions over 0.8 m from a centerline. Queue means displacement
under 0.1 m between consecutive one-second frames.
"""
import collections
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'data/output_data/tsc/cityflow_dqn_spillback_guard/cityflow_xuancheng_0403h00_odr_guard/xuancheng_dqn_lane_max_0403h00_odr_seed0_200'
TARGET = '34180200006536'
START, END = 1000, 1500


def main():
    net = json.loads((ROOT / 'data/raw_data/xuancheng/roadnet_xuancheng250319.json').read_text())
    nodes = {n['id']: n for n in net['intersections']}
    roads = {r['id']: r for r in net['roads']}
    upstream = roads['34180204234']['startIntersection']
    lanes = {}
    for road in roads.values():
        if road['endIntersection'] not in (TARGET, upstream) and road['startIntersection'] != TARGET:
            continue
        if len(road['points']) != 2:
            raise ValueError('This local audit requires straight roads')
        a, b = road['points']
        dx, dy = b['x'] - a['x'], b['y'] - a['y']
        length = math.hypot(dx, dy)
        ux, uy = dx / length, dy / length
        lo = 0 if nodes[road['startIntersection']]['virtual'] else nodes[road['startIntersection']]['width']
        hi = length - (0 if nodes[road['endIntersection']]['virtual'] else nodes[road['endIntersection']]['width'])
        offset = 0
        for index, lane in enumerate(road['lanes']):
            center = offset + lane['width'] / 2
            lanes[f"{road['id']}_{index}"] = (a['x'], a['y'], ux, uy, lo, hi, center)
            offset += lane['width']
    stats = {k: {'max_vehicles': 0, 'max_stopped': 0, 'stopped_vehicle_seconds': 0,
                 'vehicles': set(), 'stopped_vehicles': set(), 'observed_downstream_exits': set()}
             for k in lanes}
    previous = {}
    last_lane = {}
    stop_runs = collections.defaultdict(int)
    longest = {}
    snapshots = {}
    window_ids = set()
    last_seen = {}
    all_green = collections.Counter()
    for t, line in enumerate((RUN / 'replay/final.txt').open()):
        parts = line.split(';')
        counts, queues = collections.Counter(), collections.Counter()
        current = {}
        for raw in parts[0].split(','):
            fields = raw.split()
            if len(fields) < 4:
                continue
            x, y, vehicle = float(fields[0]), float(fields[1]), fields[3]
            current[vehicle] = (x, y)
            old = previous.get(vehicle)
            stopped = old is not None and math.hypot(x - old[0], y - old[1]) < .1
            stop_runs[vehicle] = stop_runs[vehicle] + 1 if stopped else 0
            candidates = []
            for lane, (ax, ay, ux, uy, lo, hi, center) in lanes.items():
                s = (x - ax) * ux + (y - ay) * uy
                cross = -(x - ax) * uy + (y - ay) * ux
                distance = abs(cross + center)
                if lo - .2 <= s <= hi + .2 and distance < .8:
                    candidates.append((distance, lane, s))
            if candidates:
                _, lane, s = min(candidates)
                if START <= t <= END:
                    st = stats[lane]
                    st['vehicles'].add(vehicle)
                    window_ids.add(vehicle)
                    counts[lane] += 1
                    if stopped:
                        st['stopped_vehicles'].add(vehicle)
                        st['stopped_vehicle_seconds'] += 1
                        queues[lane] += 1
                        if stop_runs[vehicle] > longest.get(lane, {}).get('seconds', 0):
                            longest[lane] = {'vehicle': vehicle, 'seconds': stop_runs[vehicle],
                                             'through_frame': t, 'position': [x, y]}
                last_lane[vehicle] = (lane, s, t)
            elif vehicle in last_lane and START <= t <= END:
                lane, old_s, old_t = last_lane[vehicle]
                ax, ay, ux, uy, lo, hi, center = lanes[lane]
                s = (x - ax) * ux + (y - ay) * uy
                if old_t == t - 1 and old_s >= hi - 12 and s > hi:
                    stats[lane]['observed_downstream_exits'].add(vehicle)
            if vehicle in window_ids:
                last_seen[vehicle] = {'frame': t, 'position': [x, y], 'stationary_seconds': stop_runs[vehicle]}
        if START <= t <= END:
            for lane in lanes:
                stats[lane]['max_vehicles'] = max(stats[lane]['max_vehicles'], counts[lane])
                stats[lane]['max_stopped'] = max(stats[lane]['max_stopped'], queues[lane])
            if t in (1000, 1100, 1200, 1300, 1400, 1500):
                snapshots[t] = {'counts': dict(counts), 'queues': dict(queues)}
            for raw in parts[1].split(','):
                if raw.startswith('34180204234 '):
                    all_green[raw.strip()] += 1
        previous = current
    for st in stats.values():
        for key, value in list(st.items()):
            if isinstance(value, set):
                st[key] = sorted(value)
    print(json.dumps({'replay': str(RUN / 'replay/final.txt'), 'frames': [START, END],
                      'method': __doc__, 'lanes': stats, 'longest_stops': longest,
                      'snapshots': snapshots, 'target_signal_frames': dict(all_green),
                      'window_vehicles_still_present_at_end': {
                          k: v for k, v in last_seen.items() if v['frame'] == 3599}}, indent=2))


if __name__ == '__main__':
    main()
