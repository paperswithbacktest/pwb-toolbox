"""Offline end-to-end research smoke tests on synthetic Tradewind fills.

No dataset access, account credentials or empirical performance claims.
"""
import unittest

import numpy as np
import pandas as pd
import tradewind as tw
from sklearn.linear_model import LinearRegression

from pwb.research_labeling import triple_barrier, meta_labels
from pwb.research_validation import PurgedCombinatorialCV
from pwb.research_statistics import (
    estimate_sharpe, probabilistic_sharpe_ratio, deflated_sharpe_ratio,
)
from pwb.research_overfitting import probability_of_backtest_overfitting


class SignalStrategy(tw.Strategy):
    params = (("signals", None),)

    def __init__(self):
        self.nav = []
        self.fees = 0.
        self.previous = None

    def next(self):
        self.nav.append(float(self.broker.getvalue()))
        signal = bool(self.p.signals[len(self) - 1])
        if signal != self.previous:
            self.order_target_percent(target=.8 if signal else 0.)
            self.previous = signal

    def notify_order(self, order):
        if order.status == order.Completed:
            self.fees += float(order.executed.comm)


def run_signals(prices, signals):
    engine = tw.Engine()
    engine.adddata(tw.feeds.PandasData(dataname=prices), name="SYNTHETIC")
    engine.addstrategy(SignalStrategy, signals=list(signals))
    engine.broker.setcash(100_000.)
    engine.broker.setcommission(commission=.001)
    strategy = engine.run()[0]
    nav = np.asarray(strategy.nav)
    if len(nav) != len(prices) or not np.isfinite(nav).all() or np.any(nav <= 0):
        raise AssertionError("invalid or unaligned NAV")
    return nav[1:] / nav[:-1] - 1, strategy.fees


class ResearchTradewindTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.dates = pd.bdate_range("2020-01-01", periods=241)
        close = 100 * np.exp(np.cumsum(rng.normal(.0005, .012, len(self.dates))))
        open_ = np.r_[close[0], close[:-1]]
        self.prices = pd.DataFrame({
            "open": open_, "high": np.maximum(open_, close) * 1.001,
            "low": np.minimum(open_, close) * .999, "close": close,
            "volume": 100_000., "openinterest": 0.,
        }, index=self.dates)

    def test_candidate_returns_to_psr_dsr_and_pbo(self):
        candidates = []
        for lookback in (3, 5, 10, 20):
            signals = (self.prices.close.pct_change(lookback) > 0).to_numpy()
            returns, fees = run_signals(self.prices, signals)
            self.assertEqual(len(returns), 240)
            self.assertGreater(fees, 0)
            candidates.append(returns)
        matrix = np.column_stack(candidates)
        estimates = [estimate_sharpe(r) for r in candidates]
        winner = max(estimates, key=lambda x: x.sharpe)
        psr = probabilistic_sharpe_ratio(winner)
        # Illustrative sensitivity assumption, not an estimate of actual independence.
        dsr = deflated_sharpe_ratio(winner, float(np.std([x.sharpe for x in estimates], ddof=1)), 4)
        self.assertTrue(0 <= dsr <= psr <= 1)
        result = probability_of_backtest_overfitting(matrix, n_blocks=8)
        self.assertEqual(len(result.splits), 70)
        self.assertTrue(0 <= result.strict_below_median <= result.pbo <= 1)

    def test_cpcv_prediction_paths_to_continuous_execution(self):
        close = self.prices.close
        indices = np.arange(5, len(close) - 3)
        events = pd.DataFrame({"end": self.dates[indices + 3], "target": .02},
                              index=self.dates[indices])
        labels = triple_barrier(close, events)
        y = meta_labels(labels.signed_return, .002)
        x = (close.to_numpy()[indices] / close.to_numpy()[indices-5] - 1)[:, None]
        # Include the feature lookback in the closed information interval.
        cv = PurgedCombinatorialCV(self.dates[indices-5], labels.exit,
                                   n_groups=6, n_test_groups=2, embargo_periods=1)
        splits = list(cv.split())
        predictions = []
        for fold in splits:
            model = LinearRegression().fit(x[fold.train], y[fold.train])
            pred = np.full(len(indices), np.nan)
            pred[fold.test] = model.predict(x[fold.test])
            predictions.append(pred)
        self.assertEqual(len(predictions), 15)
        total_fees = 0.
        for path in cv.path_assignment():
            stitched = np.full(len(indices), np.nan)
            for group, split_id in enumerate(path):
                rows = cv.group_indices(group)
                stitched[rows] = predictions[split_id][rows]
            self.assertTrue(np.isfinite(stitched).all())
            # Every prediction is executed on its decision date, with ordinary
            # next-open fills and one continuous broker across group boundaries.
            signals = np.zeros(len(close), dtype=bool)
            signals[indices] = stitched > .5
            returns, fees = run_signals(self.prices, signals)
            self.assertEqual(len(returns), 240)
            self.assertTrue(np.isfinite(returns).all())
            total_fees += fees
        self.assertGreater(total_fees, 0)
        # The paths are NOT prospective evidence: training can include later dates.


if __name__ == "__main__":
    unittest.main()
