import unittest
from math import erf, sqrt

import numpy as np

from pwb.research_statistics import (
    SharpeEstimate,
    deflated_sharpe_ratio,
    estimate_sharpe,
    expected_maximum_sharpe,
    probabilistic_sharpe_ratio,
)


class ResearchStatisticsTest(unittest.TestCase):
    def test_symmetric_returns(self):
        estimate = estimate_sharpe([-1, 0, 2, 3])
        self.assertAlmostEqual(estimate.sharpe, 1 / sqrt(10 / 3))
        self.assertEqual(estimate.observations, 4)
        self.assertAlmostEqual(estimate.skewness, 0)
        self.assertAlmostEqual(estimate.kurtosis, 34 / 25)

    def test_scale_invariance(self):
        r = np.array([-0.03, 0.01, 0.02, 0.05, 0.04, -0.02])
        a, b = estimate_sharpe(r), estimate_sharpe(r * 100)
        for key in ("sharpe", "skewness", "kurtosis"):
            self.assertAlmostEqual(getattr(a, key), getattr(b, key))

    def test_psr_normal_moments(self):
        x = SharpeEstimate(0.1, 101, 0.0, 3.0)
        z = 0.1 * 10 / sqrt(1 + 0.1 ** 2 / 2)
        self.assertAlmostEqual(probabilistic_sharpe_ratio(x),
                               (1 + erf(z / sqrt(2))) / 2)
        self.assertAlmostEqual(probabilistic_sharpe_ratio(x, 0.1), 0.5)

    def test_psr_non_normal_moments(self):
        x = SharpeEstimate(0.2, 101, -1.0, 5.0)
        z = (0.2 - 0.1) * 10 / sqrt(1 + 0.2 + 0.04)
        self.assertAlmostEqual(probabilistic_sharpe_ratio(x, 0.1),
                               (1 + erf(z / sqrt(2))) / 2)

    def test_expected_maximum_known_quantiles(self):
        # N=10: quantiles at .9 and 1-1/(10e), rounded independently.
        expected = .05 * ((1 - .5772156649015329) * 1.2815515655
                          + .5772156649015329 * 1.789)  # second rounded
        self.assertAlmostEqual(expected_maximum_sharpe(.05, 10),
                               expected, delta=.0001)

    def test_deflation_and_one_trial(self):
        x = SharpeEstimate(.15, 252, 0, 3)
        self.assertEqual(deflated_sharpe_ratio(x, 0, 1),
                         probabilistic_sharpe_ratio(x))
        self.assertLess(deflated_sharpe_ratio(x, .05, 100),
                        deflated_sharpe_ratio(x, .05, 10))
        self.assertLess(deflated_sharpe_ratio(x, .05, 10),
                        probabilistic_sharpe_ratio(x))

    def test_invalid_inputs(self):
        for r in ([1, 2], [1, 1, 1, 1], [1, 2, 3, np.nan],
                  [[1, 2], [3, 4]]):
            with self.subTest(r=r), self.assertRaises(ValueError):
                estimate_sharpe(r)
        for std, n in ((0, 3), (-.1, 2), (.1, 0), (.1, 2.5), (.1, True)):
            with self.subTest(std=std, n=n), self.assertRaises(ValueError):
                expected_maximum_sharpe(std, n)
        for x in (SharpeEstimate(.2, 3, 0, 3),
                  SharpeEstimate(.2, 10, 0, 0),
                  SharpeEstimate(.2, 10, 2, 3)):
            with self.subTest(x=x), self.assertRaises(ValueError):
                probabilistic_sharpe_ratio(x)


if __name__ == "__main__":
    unittest.main()
