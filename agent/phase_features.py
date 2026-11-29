"""Phase-aware features for heterogeneous CityFlow signal plans.

The original FRAP/MPLight configurations assume a homogeneous 12-movement,
4/8-phase grid.  Real networks such as Xuancheng have a different number of
incoming lanes and green phases at every junction.  This helper projects each
actual green phase to two representative demand entries (the first two
incoming lanes released by that phase), yielding a fixed 16-entry vector for
at most eight phases.  It is deliberately driven by CityFlow's road-link
metadata rather than a hand-written signal-order table.
"""

import numpy as np


MAX_PHASES = 8


def build_phase_lane_pairs(intersection, lane_generator, max_phases=MAX_PHASES):
    """Return indices of up to two released incoming lanes for each phase."""
    lane_index = {
        lane_id: index
        for index, road_lanes in enumerate(lane_generator.lanes)
        for lane_id in road_lanes
    }
    pairs = []
    for start_lanes in intersection.phase_available_startlanes:
        active = sorted({lane_index[lane] for lane in start_lanes if lane in lane_index})
        if not active:
            # A malformed/empty phase should remain executable without making
            # an invalid tensor index.  Its feature is simply zero demand.
            pairs.append((None, None))
        elif len(active) == 1:
            pairs.append((active[0], active[0]))
        else:
            pairs.append((active[0], active[1]))
    if len(pairs) > max_phases:
        raise ValueError(
            f"{intersection.id} has {len(pairs)} controllable phases; "
            f"the heterogeneous FRAP adapter supports at most {max_phases}"
        )
    return pairs


def phase_feature(raw_observation, lane_pairs, max_phases=MAX_PHASES):
    """Create the fixed phase-oriented demand vector used by FRAP/MPLight."""
    feature = np.zeros(max_phases * 2, dtype=np.float32)
    for phase, (first, second) in enumerate(lane_pairs):
        if first is not None:
            feature[2 * phase] = raw_observation[first]
        if second is not None:
            feature[2 * phase + 1] = raw_observation[second]
    return feature
