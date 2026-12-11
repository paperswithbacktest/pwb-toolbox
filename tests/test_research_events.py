import unittest

import numpy as np
import pandas as pd

from pwb.research_events import cusum_events, activity_bars
from pwb.research_sizing import probability_bet_size
from pwb.research_sampling import event_indicator, return_attribution_weights


class ResearchEventsTest(unittest.TestCase):
    def setUp(self):
        self.dates = pd.date_range("2020-01-01", periods=6, freq="D")

    def test_cusum_and_prefix(self):
        close = pd.Series(np.exp([0, .06, .12, .07, .01, .13]), index=self.dates)
        expected = self.dates[[2, 4, 5]]
        self.assertTrue(cusum_events(close, .1).equals(expected))
        self.assertTrue(cusum_events(close.iloc[:4], .1).equals(expected[:1]))
        self.assertTrue(cusum_events(close, pd.Series(.1, index=self.dates)).equals(expected))
        with self.assertRaises(ValueError):
            cusum_events(close, pd.Series(.1, index=self.dates[::-1]))
        with self.assertRaises(ValueError):
            cusum_events(close, 0)

    def test_bars_conserve_trades_and_overshoot(self):
        t = pd.DataFrame({"price": [10, 12, 11, 9, 8, 10],
                          "size": [2, 3, 5, 1, 2, 1]}, index=self.dates)
        v = activity_bars(t, 4, kind="volume", include_partial=True)
        self.assertEqual(list(v.ticks), [2, 1, 3])
        self.assertEqual(list(v.volume), [5, 5, 4])
        self.assertEqual(list(v.complete), [True, True, True])
        self.assertEqual(v.volume.sum(), t["size"].sum())
        self.assertEqual(v.notional.sum(), (t.price * t["size"]).sum())
        self.assertEqual(tuple(v.iloc[0][["open","high","low","close"]]), (10,12,10,12))
        d = activity_bars(t, 50, kind="dollar", include_partial=True)
        self.assertEqual(list(d.notional), [56, 55, 35])
        self.assertEqual(list(d.complete), [True, True, False])
        self.assertEqual(len(activity_bars(t, 50)), 2)

    def test_tick_bars_prefix_and_same_timestamp(self):
        idx = self.dates[[0, 0, 1, 2, 2, 3]]
        t = pd.DataFrame({"price": [1,2,3,4,5,6], "size": 1}, index=idx)
        full = activity_bars(t, 2, kind="tick")
        pd.testing.assert_frame_equal(activity_bars(t.iloc[:5], 2, kind="tick"),
                                      full.iloc[:2])
        self.assertEqual(full.iloc[0].start, full.iloc[0].end)
        with self.assertRaises(ValueError):
            activity_bars(t, 2.5, kind="tick")
        with self.assertRaises(ValueError):
            activity_bars(t.iloc[::-1], 2, kind="tick")

    def test_event_indicator_and_weights(self):
        # Return at a timestamp covers the preceding bar-to-bar move.
        starts, ends = self.dates[[0,1]], self.dates[[3,4]]
        a = event_indicator(self.dates, starts, ends)
        np.testing.assert_array_equal(a, [[0,0],[1,0],[1,1],[1,1],[0,1],[0,0]])
        # First event: 0.1 + .2/2 - .2/2 = .1. Second: .2/2 - .2/2 + .3 = .3.
        w = return_attribution_weights(a, [0,.1,.2,-.2,.3,0])
        np.testing.assert_allclose(w, [.5, 1.5])
        with self.assertRaises(ValueError):
            return_attribution_weights(a, np.zeros(6))
        with self.assertRaises(ValueError):
            event_indicator(self.dates, starts, self.dates[[0,4]])
        with self.assertRaises(ValueError):
            event_indicator(self.dates, starts, self.dates[[3,4]] + pd.Timedelta(hours=1))

    def test_probability_size(self):
        p = np.array([0,.25,.5,.75,1])
        result = probability_bet_size(p)
        self.assertEqual(list(result[:3]), [0,0,0])
        self.assertEqual(result[-1], 1)
        self.assertGreater(result[3], 0)
        self.assertLess(result[3], 1)
        np.testing.assert_allclose(probability_bet_size(p, side=-1), -result)
        self.assertEqual(probability_bet_size(0, allow_reversal=True), -1)
        self.assertAlmostEqual(probability_bet_size(1/3, n_classes=3), 0)
        with self.assertRaises(ValueError):
            probability_bet_size([1.1])
        with self.assertRaises(ValueError):
            probability_bet_size([.5], side=[0])


if __name__ == "__main__":
    unittest.main()
