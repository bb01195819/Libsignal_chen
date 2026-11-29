import unittest

import numpy as np

from agent.dqn_flat_lane_max_neighbor_comm import aggregate_neighbor_stats


class AggregateNeighborStatsTests(unittest.TestCase):
    def test_empty_group_is_zero(self):
        np.testing.assert_array_equal(
            aggregate_neighbor_stats([]), np.zeros(4, dtype=np.float32)
        )

    def test_mean_and_max_are_permutation_invariant(self):
        rows = [(0.2, 0.5), (0.8, 0.1), (0.4, 0.9)]
        expected = np.asarray([0.46666667, 0.8, 0.5, 0.9], dtype=np.float32)
        np.testing.assert_allclose(aggregate_neighbor_stats(rows), expected)
        np.testing.assert_allclose(aggregate_neighbor_stats(rows[::-1]), expected)

    def test_rejects_wrong_width(self):
        with self.assertRaisesRegex(ValueError, "shape"):
            aggregate_neighbor_stats([[1.0, 2.0, 3.0]])


if __name__ == "__main__":
    unittest.main()
