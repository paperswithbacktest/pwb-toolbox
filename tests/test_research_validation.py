import unittest
from itertools import product

import numpy as np
import pandas as pd

from pwb.research_validation import PurgedCombinatorialCV


class ResearchValidationTest(unittest.TestCase):
    def setUp(self):
        self.dates = pd.date_range("2020-01-01", periods=30, freq="D")

    def test_purge_closed_boundaries(self):
        cv = PurgedCombinatorialCV(self.dates, self.dates + pd.Timedelta(days=2),
                                  n_groups=3)
        fold = list(cv.split())[1]
        np.testing.assert_array_equal(fold.test, np.arange(10, 20))
        np.testing.assert_array_equal(fold.train,
                                      np.r_[np.arange(8), np.arange(22, 30)])

    def test_embargo_after_label_end(self):
        cv = PurgedCombinatorialCV(self.dates, self.dates + pd.Timedelta(days=2),
                                  n_groups=3, embargo_periods=2)
        np.testing.assert_array_equal(list(cv.split())[1].train,
                                      np.r_[np.arange(8), np.arange(24, 30)])

    def test_disconnected_groups_do_not_purge_gap(self):
        cv = PurgedCombinatorialCV(self.dates, self.dates,
                                  n_groups=6, n_test_groups=2)
        fold = next(f for f in cv.split() if f.test_groups == (0, 3))
        np.testing.assert_array_equal(fold.train,
                                      np.r_[np.arange(5, 15), np.arange(20, 30)])

    def test_panel_keeps_equal_starts_together(self):
        starts = self.dates.repeat(3)
        cv = PurgedCombinatorialCV(starts, starts, n_groups=4, n_test_groups=2)
        for fold in cv.split():
            for date in self.dates:
                rows = np.flatnonzero(starts == date)
                self.assertIn(np.isin(rows, fold.test).sum(), (0, 3))
                self.assertIn(np.isin(rows, fold.train).sum(), (0, 3))

    def test_overlap_against_pairwise_oracle(self):
        rng = np.random.default_rng(42)
        starts = self.dates.repeat(2)
        ends = starts + pd.to_timedelta(rng.integers(0, 5, len(starts)), unit="D")
        cv = PurgedCombinatorialCV(starts, ends, n_groups=5, n_test_groups=2)
        for fold in cv.split():
            expected = [i for i in range(len(starts)) if i not in fold.test
                        and not any(starts[i] <= ends[j] and starts[j] <= ends[i]
                                    for j in fold.test)]
            np.testing.assert_array_equal(fold.train, expected)
            self.assertTrue(all(ends[i] < starts[j] or ends[j] < starts[i]
                                for i, j in product(fold.train, fold.test)))

    def test_cpcv_paths_use_each_test_block_once(self):
        cv = PurgedCombinatorialCV(self.dates, self.dates,
                                  n_groups=6, n_test_groups=2)
        folds = list(cv.split())
        self.assertEqual(cv.get_n_splits(), 15)
        self.assertEqual(cv.n_paths, 5)
        paths = cv.path_assignment()
        self.assertEqual(paths.shape, (5, 6))
        actual = [(s, g) for path in paths for g, s in enumerate(path)]
        expected = [(s, g) for s, fold in enumerate(folds) for g in fold.test_groups]
        self.assertEqual(sorted(actual), sorted(expected))
        for path in paths:
            reconstructed = np.concatenate([
                cv.group_indices(g) for g, s in enumerate(path)
                if g in folds[s].test_groups
            ])
            np.testing.assert_array_equal(reconstructed, np.arange(30))

    def test_bad_inputs(self):
        for kwargs in ({"n_groups": 1}, {"n_groups": 31},
                       {"n_test_groups": 5}, {"embargo_periods": -1},
                       {"n_groups": 30, "n_test_groups": 15}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                PurgedCombinatorialCV(self.dates, self.dates, **kwargs)
        for starts, ends in ((self.dates[::-1], self.dates),
                             (self.dates, self.dates[:-1]),
                             (self.dates, self.dates - pd.Timedelta(days=1)),
                             ([pd.NaT] * 30, self.dates),
                             (range(30), range(30))):
            with self.subTest(starts=starts), self.assertRaises(ValueError):
                PurgedCombinatorialCV(starts, ends)

    def test_empty_training_is_rejected(self):
        ends = [self.dates[-1]] * len(self.dates)
        cv = PurgedCombinatorialCV(self.dates, ends, n_groups=3)
        with self.assertRaises(ValueError):
            next(cv.split())


if __name__ == "__main__":
    unittest.main()
