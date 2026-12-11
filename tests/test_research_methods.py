import unittest

import numpy as np
import pandas as pd

from pwb.research_labeling import triple_barrier, meta_labels
from pwb.research_features import fractional_weights, fractional_difference
from pwb.research_sampling import average_uniqueness, sequential_bootstrap
from pwb.research_allocation import hierarchical_risk_parity


class ResearchMethodsTest(unittest.TestCase):
    def test_barriers_long_short_expiry(self):
        dates = pd.date_range("2020-01-01", periods=5)
        close = pd.Series([100., 125., 100., 75., 100.], index=dates)
        events = pd.DataFrame({"end": [dates[2], dates[4], dates[4]],
                               "target": [.25, .25, .5],
                               "side": [1, -1, 1]},
                              index=dates[[0, 2, 1]])
        result = triple_barrier(close, events)
        np.testing.assert_array_equal(result.label, [1, 1, 0])
        self.assertEqual(list(result.exit), list(dates[[1, 3, 4]]))
        np.testing.assert_allclose(result.signed_return, [.25, .25, -.2])

    def test_vertical_touch_and_disabled_barrier(self):
        dates = pd.date_range("2020-01-01", periods=3)
        close = pd.Series([100., 100., 75.], index=dates)
        events = pd.DataFrame({"end": [dates[2]], "target": [.25]}, index=dates[:1])
        self.assertEqual(triple_barrier(close, events).label.iloc[0], -1)
        self.assertEqual(triple_barrier(close, events, stop_multiple=0).label.iloc[0], 0)
        events["end"] = dates[2] + pd.Timedelta(days=1)
        with self.assertRaises(ValueError):
            triple_barrier(close, events)

    def test_exact_decimal_return_touches_barrier_before_expiry(self):
        dates = pd.date_range("2020-01-01", periods=3)
        close = pd.Series([100., 80., 100.], index=dates)
        events = pd.DataFrame({"end": [dates[2]], "target": [.2]}, index=dates[:1])
        for side in (1, -1):
            with self.subTest(side=side):
                result = triple_barrier(close, events.assign(side=side)).iloc[0]
                self.assertEqual(result.exit, dates[1])
                self.assertEqual(result.label, -side)
                self.assertEqual(result.signed_return, -.2 * side)

    def test_meta_labels_costs(self):
        np.testing.assert_array_equal(meta_labels([.01, -.01, .02], [.01, 0, .01]),
                                      [0, 0, 1])
        with self.assertRaises(ValueError):
            meta_labels([.01], -.01)

    def test_fractional_weights(self):
        np.testing.assert_allclose(fractional_weights(.5, tolerance=.06),
                                   [1., -.5, -.125, -.0625])
        x = [1., 3., 6., 10.]
        np.testing.assert_allclose(fractional_difference(x, 0), x)
        np.testing.assert_allclose(fractional_difference(x, 1),
                                   [np.nan, 2, 3, 4], equal_nan=True)
        with self.assertRaises(ValueError):
            fractional_weights(.5, max_terms=2)

    def test_fractional_causality(self):
        x = np.arange(100, dtype=float)
        before = fractional_difference(x, .5, tolerance=.01)
        x[60:] += 1000
        np.testing.assert_allclose(before[:60],
                                   fractional_difference(x, .5, tolerance=.01)[:60],
                                   equal_nan=True)

    def test_uniqueness(self):
        a = [[1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]]
        np.testing.assert_allclose(average_uniqueness(a), [.75, .75, 1.])
        draws = sequential_bootstrap(a, sample_length=20, seed=7)
        np.testing.assert_array_equal(draws, sequential_bootstrap(a, sample_length=20, seed=7))
        self.assertTrue(np.all((draws >= 0) & (draws < 3)))

    def test_bootstrap_penalizes_overlap(self):
        # Independent oracle for draws: manually compute hypothetical
        # uniqueness on each active bar, with the same seeded RNG.
        a = np.array([[1, 1, 0], [1, 1, 0], [0, 1, 1], [0, 0, 1]])
        rng = np.random.default_rng(42)
        selected = []
        for _ in range(30):
            c = a[:, selected].sum(axis=1)
            p = np.array([np.mean(1 / (c[a[:, j] == 1] + 1))
                          for j in range(a.shape[1])])
            selected.append(rng.choice(3, p=p / p.sum()))
        np.testing.assert_array_equal(sequential_bootstrap(a, sample_length=30, seed=42),
                                      selected)
        with self.assertRaises(ValueError):
            average_uniqueness([[1, 0]])

    def test_hrp_diagonal(self):
        cov = np.diag([1., 4., 9., 16.])
        expected = 1 / np.diag(cov)
        np.testing.assert_allclose(hierarchical_risk_parity(cov), expected / expected.sum())
        np.testing.assert_allclose(hierarchical_risk_parity(cov * 100), expected / expected.sum())
        np.testing.assert_array_equal(hierarchical_risk_parity([[2]]), [1.])

    def test_hrp_clusters(self):
        cov = np.array([[1, .9, 0, 0], [.9, 1, 0, 0],
                        [0, 0, 4, 3.6], [0, 0, 3.6, 4]])
        np.testing.assert_allclose(hierarchical_risk_parity(cov), [.4, .4, .1, .1])
        with self.assertRaises(ValueError):
            hierarchical_risk_parity([[1, 2], [2, 1]])
        with self.assertRaises(ValueError):
            hierarchical_risk_parity([[1, 0], [1, 1]])


if __name__ == "__main__":
    unittest.main()
