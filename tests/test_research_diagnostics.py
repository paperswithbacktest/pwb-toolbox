import unittest

import numpy as np
import pandas as pd
from scipy.stats import norm

from pwb.research_diagnostics import (
    effective_trial_count, dsr_sensitivity, minimum_track_record_length,
    average_active_bets,
)
from pwb.research_statistics import SharpeEstimate, probabilistic_sharpe_ratio


class TrialDiagnosticsTest(unittest.TestCase):
    def test_duplicates_missing_and_independent(self):
        x=np.tile([-1.,1.,-1.,1.],20)
        y=np.tile([-1.,-1.,1.,1.],20)
        m=np.column_stack([x,x,-x,y,np.full(len(x),np.nan)])
        d=effective_trial_count(m,unobserved_trials=1)
        self.assertAlmostEqual(d.effective_trials,4)
        self.assertEqual(d.raw_trials,6)
        self.assertEqual(d.rounded_trials,4)
        self.assertEqual(d.clusters[0],(0,1,2))
        self.assertEqual(d.unmeasured,(4,))
        self.assertEqual(effective_trial_count(np.column_stack([x,x])).effective_trials,2)
        self.assertEqual(effective_trial_count(np.column_stack([x,y])).effective_trials,2)
        with self.assertRaises(ValueError):
            effective_trial_count(m,threshold=0)

    def test_dsr_sensitivity(self):
        x=np.tile([-1.,1.],40)
        d=effective_trial_count(np.column_stack([x,x,x,x]))
        r=dsr_sensitivity(SharpeEstimate(.1,252,0,3),.02,d)
        self.assertGreaterEqual(r["effective_count_dsr"],r["raw_count_dsr"])

    def test_minimum_track_record(self):
        s=SharpeEstimate(.1,252,0,3)
        n=minimum_track_record_length(s)
        expected=1+(1+.1**2/2)*(norm.ppf(.95)/.1)**2
        self.assertEqual(n,int(np.ceil(expected)))
        self.assertGreaterEqual(probabilistic_sharpe_ratio(SharpeEstimate(.1,n,0,3)),.95)
        self.assertLess(probabilistic_sharpe_ratio(SharpeEstimate(.1,n-1,0,3)),.95)
        self.assertEqual(minimum_track_record_length(s,benchmark_sharpe=.1),float("inf"))

    def test_active_bets_sweep(self):
        t=pd.date_range("2020-01-01",periods=7)
        a,b=t[[1,2,4]],t[[4,5,6]]
        sizes=np.array([.8,-.4,.6])
        actual=average_active_bets(t,a,b,sizes)
        expected=[sizes[(a<=d)&(d<b)].mean() if ((a<=d)&(d<b)).any() else 0 for d in t]
        np.testing.assert_allclose(actual,expected)
        np.testing.assert_allclose(actual,[0,.8,.2,.2,.1,.6,0])
        with self.assertRaises(ValueError):
            average_active_bets(t,a,b,[2,0,0])


if __name__=="__main__":
    unittest.main()
