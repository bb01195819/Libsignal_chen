from types import SimpleNamespace
import unittest

import numpy as np

from common.queue_head_observation import QueueHeadObservation, next_road
from common.traffic_observation import TrafficObservation


class QueueHeadObservationTest(unittest.TestCase):
    def test_prefers_leading_stopped_vehicle_and_uses_its_actual_route_and_space(self):
        speeds = {"head": 0, "back": 0, "moving": 1}
        info = {"head": {"route": "in right"}, "back": {"route": "in left"}}
        engine = SimpleNamespace(
            get_vehicle_speed=lambda: speeds,
            get_vehicle_distance=lambda: {"head": 8, "back": 4, "moving": 9},
            get_vehicle_info=info.__getitem__,
        )
        inter = SimpleNamespace(id="i", phases=[1, 2], phase_available_lanelinks=[
            [("in_0", "left_0")], [("in_0", "right_0")],
        ])
        world = SimpleNamespace(interval=1, intersections=[inter], eng=engine,
                                dic_lane_vehicle_current_step={"in_0": list(speeds)})
        index = {"in_0": 0, "left_0": 1, "right_0": 2}
        lanes = {lane: lane.rsplit("_", 1)[0] for lane in index}
        observation = QueueHeadObservation(world, index, lanes, {"i": slice(0, 2)},
                                           np.full(3, 10, dtype=np.float32))
        for _ in range(130):
            observation.step()
        observation.snapshot(np.array([3, 0, 9], dtype=np.float32))
        np.testing.assert_array_equal(observation.wait_only, [0, 1])
        np.testing.assert_array_equal(observation.wait_tail, [0, 0])
        np.testing.assert_array_equal(observation.wait_with_space, [0, 0])
        observation.snapshot(np.array([3, 0, 8], dtype=np.float32))
        np.testing.assert_array_equal(observation.wait_with_space, [0, 1])
        self.assertEqual(observation.summary()["queue_head_overdue_releasable_samples"], 1)
        speeds["head"] = 1
        observation.step()
        self.assertNotIn("head", observation.waits)
        observation.reset()
        self.assertEqual(observation.summary()["queue_head_samples"], 0)

    def test_ambiguous_or_missing_route_does_not_guess_turn(self):
        self.assertEqual(next_road("up in right", "in"), "right")
        self.assertIsNone(next_road("in left in right", "in"))
        self.assertIsNone(next_road("up in", "in"))
        self.assertIsNone(next_road("", "in"))

    def test_independent_space_is_for_the_longest_waiting_head_on_the_phase(self):
        vehicles = {"z_0": ["second"], "a_0": ["first"]}
        routes = {"first": "a out1", "second": "z out2"}
        lanes = ("a_0", "z_0", "out1_0", "out1_1", "out2_0", "wrong_0")
        inter = SimpleNamespace(id="i", phases=[1], phase_available_lanelinks=[[
            ("z_0", "out2_0"), ("a_0", "out1_0"), ("a_0", "out1_1"), ("a_0", "wrong_0"),
        ]])
        engine = SimpleNamespace(
            get_vehicle_distance=lambda: {"first": 1, "second": 1},
            get_vehicle_info=lambda vehicle: {"route": routes[vehicle]},
        )
        world = SimpleNamespace(interval=1, intersections=[inter], eng=engine,
                                dic_lane_vehicle_current_step=vehicles)
        index = dict(zip(lanes, range(len(lanes))))
        lane_roads = {lane: lane.rsplit("_", 1)[0] for lane in index}
        rows = {"i": slice(0, 1)}
        queue = QueueHeadObservation(world, index, lane_roads, rows, np.full(6, 10.0),
                                     track_wait_tail=True)
        queue.waits = {"first": 96, "second": 96}
        queue.snapshot(np.array([1, 1, 10, 8, 0, 0]))
        np.testing.assert_allclose(queue.wait_only, [0.8])
        np.testing.assert_allclose(queue.head_space, [0.2])
        queue.waits["second"] = 48
        queue.snapshot(np.array([1, 1, 10, 10, 0, 0]))
        np.testing.assert_allclose(queue.wait_only, [0.8])
        np.testing.assert_allclose(queue.wait_with_space, [0.4])
        np.testing.assert_array_equal(queue.head_space, [0])

        tracker = TrafficObservation.__new__(TrafficObservation)
        tracker.values = np.zeros((1, 5), dtype=np.float32)
        tracker.phase_rows = rows
        tracker.queue_heads = queue
        np.testing.assert_allclose(tracker.features("i", ["wait_plus_space"]), [[.8, 0, 0, 0, 0]])
        queue.snapshot(np.array([1, 1, 10, 8, 0, 0]))
        np.testing.assert_allclose(tracker.features("i", ["wait_plus_space"]), [[.8, 0, 0, .2, 0]])
        np.testing.assert_allclose(tracker.features("i", ["wait_only"]), [[.8, 0, 0, 0, 0]])

        queue.waits = {"first": 120, "second": 180}
        queue.snapshot(np.array([1, 1, 10, 8, 0, 0]))
        np.testing.assert_allclose(tracker.features("i", ["wait_plus_tail"]), [[1, 0, 0, .5, 0]])
        np.testing.assert_allclose(tracker.features("i", ["wait_plus_space"]), [[1, 0, 0, .2, 0]])
        queue.waits["second"] = 240
        queue.snapshot(np.array([1, 1, 10, 8, 0, 0]))
        np.testing.assert_allclose(tracker.features("i", ["wait_plus_tail"]), [[1, 0, 0, 1, 0]])
        np.testing.assert_allclose(tracker.features("i", ["wait_only"]), [[1, 0, 0, 0, 0]])

    def test_tail_tracks_consecutive_stops_from_120_to_240_seconds(self):
        speeds = {"head": 0}
        engine = SimpleNamespace(get_vehicle_speed=lambda: speeds)
        world = SimpleNamespace(interval=1, intersections=[], eng=engine)
        queue = QueueHeadObservation(world, {}, {}, {}, np.empty(0), track_wait_tail=True)
        for _ in range(241):
            queue.step()
        self.assertEqual(queue.waits, {"head": 240})
        speeds["head"] = 1
        queue.step()
        speeds["head"] = 0
        queue.step()
        self.assertEqual(queue.waits, {"head": 1})


if __name__ == "__main__":
    unittest.main()
