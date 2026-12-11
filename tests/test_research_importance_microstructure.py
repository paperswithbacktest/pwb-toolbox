import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

from pwb.research_importance import purged_feature_importance
from pwb.research_validation import PurgedCombinatorialCV
from pwb.research_microstructure import (
    tick_rule, roll_spread, amihud_illiquidity, shannon_entropy,
    conditional_entropy,
)


class FeatureImportanceTest(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(42).normal(size=(120, 2))
        self.y = 3 * self.x[:, 0]
        dates = pd.bdate_range("2020-01-01", periods=len(self.x))
        self.cv = PurgedCombinatorialCV(dates, dates, n_groups=4)

    def test_permutation_and_single(self):
        kwargs = dict(scoring="neg_mean_squared_error", seed=5)
        perm = purged_feature_importance(LinearRegression(), self.x, self.y,
                                         self.cv, **kwargs)
        self.assertEqual(perm.per_split.shape, (4, 2))
        self.assertGreater(perm.mean[0], 1)
        self.assertAlmostEqual(perm.mean[1], 0, places=10)
        np.testing.assert_allclose(perm.baseline_scores, 0, atol=1e-10)
        repeat = purged_feature_importance(LinearRegression(), self.x, self.y,
                                           self.cv, **kwargs)
        np.testing.assert_array_equal(perm.per_split, repeat.per_split)
        single = purged_feature_importance(LinearRegression(), self.x, self.y,
                                           self.cv, method="single", **kwargs)
        self.assertAlmostEqual(single.mean[0], 0, places=10)
        self.assertLess(single.mean[1], -1)

    def test_impurity(self):
        mdi = purged_feature_importance(DecisionTreeRegressor(max_depth=2, random_state=3),
                                        self.x, self.y, self.cv,
                                        scoring="neg_mean_squared_error", method="impurity")
        np.testing.assert_allclose(mdi.mean, [1, 0])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            purged_feature_importance(LinearRegression(), self.x[:-1], self.y[:-1],
                                      self.cv, scoring="r2")
        with self.assertRaises(ValueError):
            purged_feature_importance(LinearRegression(), self.x, self.y, self.cv,
                                      scoring=None)
        with self.assertRaises(ValueError):
            purged_feature_importance(LinearRegression(), self.x, self.y, self.cv,
                                      scoring="r2", method="impurity")


class MicrostructureTest(unittest.TestCase):
    def test_tick_rule(self):
        p = [10, 10, 11, 11, 9, 9, 10]
        np.testing.assert_array_equal(tick_rule(p), [0,0,1,1,-1,-1,1])
        np.testing.assert_array_equal(tick_rule(p[:4]), tick_rule(p)[:4])

    def test_roll(self):
        self.assertAlmostEqual(roll_spread([10,11,10,11,10,11]), 2*np.sqrt(4/3))
        self.assertTrue(np.isnan(roll_spread([10,11,13,16,20,25])))
        self.assertEqual(roll_spread([10,11,12,13]), 0)

    def test_amihud(self):
        self.assertAlmostEqual(amihud_illiquidity([.02,-.04], [100,200]), .0002)
        with self.assertRaises(ValueError):
            amihud_illiquidity([.02], [0])
        with self.assertRaises(ValueError):
            amihud_illiquidity([.02,.04], [100])

    def test_entropy(self):
        self.assertEqual(shannon_entropy([1,0,1,0]), 1)
        self.assertEqual(shannon_entropy(["a","a"]), 0)
        self.assertEqual(conditional_entropy([0,1,0,1,0], order=1), 0)
        # Each context has equally frequent next 0 and 1.
        self.assertEqual(conditional_entropy([0,0,1,1,0], order=1), 1)
        self.assertEqual(conditional_entropy([0,1,0,1], order=0), 1)
        with self.assertRaises(ValueError):
            shannon_entropy([0, np.nan])
        with self.assertRaises(ValueError):
            conditional_entropy([0,1], order=2)


if __name__ == "__main__":
    unittest.main()
