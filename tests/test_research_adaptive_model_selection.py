import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pwb.research_adaptive_bars import adaptive_bars
from pwb.research_model_selection import (
    purged_walk_forward, nested_walk_forward, calibrate_binary,
)


class AdaptiveBarsTest(unittest.TestCase):
    def setUp(self):
        dates = pd.date_range("2020-01-01", periods=12, freq="s")
        self.trades = pd.DataFrame({"price": np.arange(10., 22.),
                                    "size": 1., "side": 1}, index=dates)
        self.args = dict(expected_ticks=4, expected_buy_activity=1.,
                         expected_sell_activity=0., min_ticks=1, max_ticks=8,
                         tick_alpha=.2, bar_alpha=.5)

    def test_constant_one_sided_ticks(self):
        bars = adaptive_bars(self.trades, **self.args)
        self.assertEqual(list(bars.ticks), [4,4,4])
        self.assertEqual(list(bars.threshold), [4,4,4])
        self.assertEqual(bars.volume.sum(), 12)
        self.assertTrue(bars.complete.all())
        self.assertTrue((bars.close_reason == "threshold").all())

    def test_runs_and_prefix_causality(self):
        tape = self.trades.copy()
        tape["side"] = [1,-1]*6
        for mode in ("runs", "imbalance"):
            for kind in ("tick", "volume", "dollar"):
                args = {**self.args, "mode":mode, "kind":kind}
                full = adaptive_bars(tape, **args)
                partial = adaptive_bars(tape.iloc[:9], **args)
                pd.testing.assert_frame_equal(partial, full.iloc[:len(partial)])
                all_bars = adaptive_bars(tape, include_partial=True, **args)
                self.assertEqual(all_bars.ticks.sum(), len(tape))
                self.assertAlmostEqual(all_bars.notional.sum(), (tape.price*tape["size"]).sum())

    def test_cap_and_partial(self):
        tape = self.trades.copy()
        tape["side"] = [1,-1]*6
        args = {**self.args,"expected_ticks":5,"max_ticks":5,
                "expected_buy_activity":100.}
        bars = adaptive_bars(tape, include_partial=True, **args)
        self.assertEqual(list(bars.ticks), [5,5,2])
        self.assertEqual(list(bars.close_reason), ["cap","cap","partial"])
        with self.assertRaises(ValueError):
            adaptive_bars(tape, **{**args,"min_ticks":6})


class ModelSelectionTest(unittest.TestCase):
    def setUp(self):
        self.dates = pd.date_range("2020-01-01", periods=120)
        self.ends = self.dates + pd.Timedelta(days=2)
        self.X = np.random.default_rng(42).normal(size=(120,2))
        self.y = 2*self.X[:,0] + .1*self.X[:,1]

    def test_forward_purge_and_equal_dates(self):
        dates = self.dates.repeat(2)
        ends = self.ends.repeat(2)
        for train, test in purged_walk_forward(dates, ends, n_splits=4):
            self.assertLess(ends[train].max(), dates[test].min())
            self.assertEqual(len(train)%2, 0)
            self.assertEqual(len(test)%2, 0)

    def test_nested_selection_isolated_from_future(self):
        estimator = make_pipeline(StandardScaler(), Ridge())
        kwargs = dict(param_grid={"ridge__alpha":[.01,100.]},
                      scoring="neg_mean_squared_error", outer_splits=3, inner_splits=2)
        original = nested_walk_forward(estimator,self.X,self.y,self.dates,self.ends,**kwargs)
        modified = self.y.copy()
        modified[original[0].test] += 1000
        changed = nested_walk_forward(estimator,self.X,modified,self.dates,self.ends,**kwargs)
        self.assertEqual(original[0].best_params, changed[0].best_params)
        self.assertEqual(original[0].inner_scores, changed[0].inner_scores)
        np.testing.assert_array_equal(original[0].prediction,changed[0].prediction)
        self.assertGreater(original[0].outer_score, changed[0].outer_score)
        with self.assertRaises(ValueError):
            nested_walk_forward(estimator,self.X,self.y,self.dates,self.ends,
                                **{**kwargs,"max_candidates":1})

    def test_calibration(self):
        labels = (self.X[:,0] > 0).astype(int)
        model = calibrate_binary(LogisticRegression(),self.X,labels,self.dates,self.ends,n_splits=3)
        p = model.predict_proba([[-2,0],[2,0]])
        np.testing.assert_allclose(p.sum(axis=1),1)
        self.assertLess(p[0,1],p[1,1])
        self.assertTrue(np.all((p>=0)&(p<=1)))
        with self.assertRaises(ValueError):
            calibrate_binary(LogisticRegression(),self.X,np.zeros(len(labels)),self.dates,self.ends)


if __name__ == "__main__":
    unittest.main()
