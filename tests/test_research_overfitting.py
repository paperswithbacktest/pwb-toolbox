import unittest
from itertools import combinations

import numpy as np

from pwb.research_overfitting import probability_of_backtest_overfitting as pbo


class ResearchOverfittingTest(unittest.TestCase):
    def setUp(self):
        self.good = np.array([1., 2., 3., 4.])
        self.bad = np.array([-3., -2., -1., 0.])

    def test_perfect_reversal(self):
        matrix = np.column_stack((np.r_[self.good, self.bad],
                                  np.r_[self.bad, self.good]))
        result = pbo(matrix, n_blocks=2)
        self.assertEqual(result.pbo, 1)
        self.assertEqual(result.strict_below_median, 1)
        self.assertEqual(len(result.splits), 2)
        self.assertEqual(result.splits[0].selected, (0,))
        self.assertEqual(result.splits[1].selected, (1,))
        self.assertAlmostEqual(result.splits[0].logits[0], -np.log(2))

    def test_consistent_winner(self):
        matrix = np.column_stack((np.tile(self.good, 2), np.tile(self.bad, 2)))
        result = pbo(matrix, n_blocks=2)
        self.assertEqual(result.pbo, 0)
        self.assertAlmostEqual(result.splits[0].logits[0], np.log(2))

    def test_exact_ties_and_column_order(self):
        matrix = np.column_stack((np.r_[self.good, self.bad],
                                  np.r_[self.good, self.good]))
        result = pbo(matrix, n_blocks=2)
        self.assertEqual(result.splits[0].selected, (0, 1))
        self.assertEqual(result.splits[0].overfit_fraction, .5)
        self.assertEqual(result.splits[1].relative_ranks, (.5,))
        self.assertEqual(result.pbo, .75)
        self.assertEqual(result.strict_below_median, .25)
        self.assertEqual(pbo(matrix[:, ::-1], n_blocks=2).pbo, result.pbo)

    def test_all_ties_are_reported(self):
        matrix = np.tile(np.tile(self.good, 2)[:, None], (1, 3))
        result = pbo(matrix, n_blocks=2)
        self.assertEqual(result.pbo, 1)
        self.assertEqual(result.strict_below_median, 0)
        self.assertEqual(result.splits[0].relative_ranks, (.5, .5, .5))

    def test_independent_partition_oracle(self):
        matrix = np.random.default_rng(42).normal(size=(48, 5))
        result = pbo(matrix, n_blocks=6)
        self.assertEqual(len(result.splits), 20)
        blocks = np.array_split(np.arange(len(matrix)), 6)
        expected = []
        for groups, evidence in zip(combinations(range(6), 3), result.splits):
            train = np.concatenate([blocks[g] for g in groups])
            test = np.setdiff1d(np.arange(len(matrix)), train)
            ins = matrix[train].mean(axis=0) / matrix[train].std(axis=0, ddof=1)
            outs = matrix[test].mean(axis=0) / matrix[test].std(axis=0, ddof=1)
            winner = np.argmax(ins)
            # No ties in this seeded sample: compute rank by counting.
            rank = (1 + np.sum(outs < outs[winner])) / 6
            self.assertEqual(evidence.in_sample_blocks, groups)
            self.assertEqual(evidence.selected, (winner,))
            self.assertAlmostEqual(evidence.relative_ranks[0], rank)
            self.assertAlmostEqual(evidence.out_of_sample_sharpe[0], outs[winner])
            expected.append(rank <= .5)
        self.assertAlmostEqual(result.pbo, np.mean(expected))
        self.assertEqual(result.n_candidates, 5)
        self.assertEqual(result.n_observations, 48)

    def test_return_units_do_not_affect_ranks(self):
        matrix = np.random.default_rng(10).normal(size=(48, 3))
        self.assertEqual(pbo(matrix).pbo, pbo(matrix * [100, 1, .01]).pbo)

    def test_validation(self):
        matrix = np.random.default_rng(42).normal(size=(16, 3))
        for kwargs in ({"n_blocks": 3}, {"n_blocks": 6}, {"n_blocks": True},
                       {"n_blocks": 1}, {"max_splits": 1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                pbo(matrix, **kwargs)
        for invalid in (matrix[:, 0], matrix[:, :1], matrix[:2],
                        np.full((16, 3), np.nan), np.ones((16, 3)),
                        np.zeros((16, 3))):
            with self.subTest(shape=invalid.shape), self.assertRaises(ValueError):
                pbo(invalid)
        with self.assertRaises(ValueError):
            pbo(np.column_stack((np.r_[np.ones(8), self.good, self.bad],
                                 matrix[:, 0])), n_blocks=2)


if __name__ == "__main__":
    unittest.main()
