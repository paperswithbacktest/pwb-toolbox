import unittest

import numpy as np
from scipy.stats import f

from pwb.research_breaks import chow_test, adf_t_statistic, bsadf_series
from pwb.research_sampling import time_decay_factors


class StructuralBreakTest(unittest.TestCase):
    def test_chow_known_break(self):
        rng = np.random.default_rng(42)
        x = np.column_stack([np.ones(100), np.linspace(-1, 1, 100)])
        y = x @ [1., 2.] + rng.normal(0, .1, 100)
        stable = chow_test(x, y, 50)
        changed = y.copy()
        changed[50:] += 3
        result = chow_test(x, changed, 50)
        self.assertGreater(result.statistic, stable.statistic)
        self.assertLess(result.p_value, .001)
        self.assertEqual((result.numerator_df, result.denominator_df), (2, 96))
        # Independent restricted/unrestricted RSS oracle.
        def rss(a, b):
            e = b - a @ np.linalg.lstsq(a, b, rcond=None)[0]
            return e @ e
        separate = rss(x[:50], changed[:50]) + rss(x[50:], changed[50:])
        expected = (rss(x, changed) - separate) / 2 / (separate / 96)
        self.assertAlmostEqual(result.statistic, expected)
        self.assertAlmostEqual(result.p_value, f.sf(expected, 2, 96))

    def test_adf_oracle_and_units(self):
        y = np.cumsum(np.random.default_rng(8).normal(size=50))
        d = np.diff(y)
        X = np.column_stack([np.ones(48), y[1:-1], d[:-1]])
        target = d[1:]
        b = np.linalg.lstsq(X, target, rcond=None)[0]
        e = target - X @ b
        variance = (e @ e) / (48 - 3) * np.linalg.inv(X.T @ X)[1,1]
        expected = b[1] / np.sqrt(variance)
        self.assertAlmostEqual(adf_t_statistic(y, lags=1), expected)
        self.assertAlmostEqual(adf_t_statistic(20 + 100*y, lags=1), expected)

    def test_bsadf_prefix_oracle(self):
        y = np.cumsum(np.random.default_rng(9).normal(size=30))
        result = bsadf_series(y, min_window=12, lags=1)
        self.assertTrue(np.isnan(result[:11]).all())
        for end in range(12, 31):
            expected = max(adf_t_statistic(y[start:end], lags=1)
                           for start in range(end-12+1))
            self.assertAlmostEqual(result[end-1], expected)
        np.testing.assert_array_equal(result[:20], bsadf_series(y[:20], min_window=12, lags=1))
        trailing = bsadf_series(y, min_window=12, max_window=12, lags=1)
        self.assertAlmostEqual(trailing[-1], adf_t_statistic(y[-12:], lags=1))
        with self.assertRaises(ValueError):
            bsadf_series(y, min_window=12, max_regressions=1)

    def test_invalid_regression(self):
        with self.assertRaises(ValueError):
            adf_t_statistic(np.ones(20))
        with self.assertRaises(ValueError):
            adf_t_statistic([1, 2, 3])
        with self.assertRaises(ValueError):
            chow_test(np.ones((10,2)), np.arange(10), 5)

    def test_time_decay(self):
        np.testing.assert_allclose(time_decay_factors([1,1,1,1], decay=.5),
                                   [.625,.75,.875,1])
        np.testing.assert_allclose(time_decay_factors([1,1,1,1], decay=-.5),
                                   [0,0,.5,1])
        np.testing.assert_allclose(time_decay_factors([.2,.3,.5], decay=0),
                                   [.2,.5,1])
        np.testing.assert_array_equal(time_decay_factors([.2,.3,.5]), np.ones(3))
        with self.assertRaises(ValueError):
            time_decay_factors([1,0])
        with self.assertRaises(ValueError):
            time_decay_factors([1,1], decay=-1)


if __name__ == "__main__":
    unittest.main()
