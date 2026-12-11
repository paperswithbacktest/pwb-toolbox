"""Leakage-aware chronological event splits for financial ML.

Original implementation of interval-overlap purging and combinatorial
cross-validation from the mathematical definitions. See López de Prado,
Advances in Financial Machine Learning (2018), chapters 7 and 12.

Closed information intervals [start, end] are conservative: touching
endpoints count as overlap. Start timestamps must be chronological; equal
timestamps are kept in the same group (e.g. cross-sectional panels).
This does not detect preprocessing leakage or guarantee forward-only fitting.
"""
from dataclasses import dataclass
from itertools import combinations
from math import comb
from numbers import Integral

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PurgedSplit:
    train: np.ndarray
    test: np.ndarray
    test_groups: tuple[int, ...]


def _integer(value, name, minimum):
    if (isinstance(value, bool) or not isinstance(value, Integral)
            or value < minimum):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _timestamps(values):
    # Reject numeric arrays: their unit is otherwise ambiguous to pandas.
    if pd.api.types.is_numeric_dtype(np.asarray(values).dtype):
        raise ValueError("use explicit datetime values, not numeric timestamps")
    dates = pd.DatetimeIndex(pd.to_datetime(values, utc=True, errors="raise"))
    if dates.hasnans:
        raise ValueError("missing event timestamps")
    # Normalize units explicitly (pandas >=2.2).
    return dates.as_unit("ns").asi8


class PurgedCombinatorialCV:
    """Split by distinct event-start timestamps, purge overlapping intervals.

    Parameters
    ----------
    starts, ends : one-dimensional datetime-like sequences
        Closed information intervals for each sample; starts sorted ascending.
        Naive timestamps are interpreted as UTC. Supply the actual information
        span, including feature lookback if it needs to be purged.
    n_groups : int
        Number of approximately equal contiguous groups of distinct starts.
    n_test_groups : int
        Number of groups held out per split; one gives ordinary purged K-fold.
    embargo_periods : int
        Number of distinct observed start timestamps excluded strictly after
        the latest interval end in each contiguous held-out group block.
        This is an observed-period count, not calendar time or row count.
    max_splits : int
        Safety bound against accidental combinatorial explosion.

    Notes
    -----
    Returned indices are positional, independent of the DataFrame index.
    Test groups may be disconnected. Purging uses the union of actual test
    intervals (not the entire convex hull of disconnected groups).
    Training can include dates after the test interval: this is not a
    forward-only deployment simulation.
    """

    def __init__(self, starts, ends, *, n_groups=5, n_test_groups=1,
                 embargo_periods=0, max_splits=10000):
        self.n_groups = _integer(n_groups, "n_groups", 2)
        self.n_test_groups = _integer(n_test_groups, "n_test_groups", 1)
        self.embargo_periods = _integer(embargo_periods, "embargo_periods", 0)
        max_splits = _integer(max_splits, "max_splits", 1)
        if self.n_test_groups >= self.n_groups:
            raise ValueError("must leave at least one group for training")
        if comb(self.n_groups, self.n_test_groups) > max_splits:
            raise ValueError("split count exceeds max_splits")
        self._starts = _timestamps(starts)
        self._ends = _timestamps(ends)
        if len(self._starts) != len(self._ends) or not len(self._starts):
            raise ValueError("starts and ends must be equally sized and nonempty")
        if np.any(self._starts[1:] < self._starts[:-1]):
            raise ValueError("starts must be sorted")
        if np.any(self._ends < self._starts):
            raise ValueError("event end precedes start")
        self._dates, inverse = np.unique(self._starts, return_inverse=True)
        if len(self._dates) < self.n_groups:
            raise ValueError("not enough distinct start timestamps")
        date_groups = np.array_split(np.arange(len(self._dates)), self.n_groups)
        self._group_by_date = np.empty(len(self._dates), dtype=int)
        for group, positions in enumerate(date_groups):
            self._group_by_date[positions] = group
        self._groups = self._group_by_date[inverse]
        self._date_index = inverse
        self._combinations = tuple(combinations(range(self.n_groups),
                                                self.n_test_groups))

    def get_n_splits(self):
        return len(self._combinations)

    @property
    def n_paths(self):
        return comb(self.n_groups - 1, self.n_test_groups - 1)

    def split(self):
        """Yield PurgedSplit in deterministic lexicographic group order.

        Raises if a fold has no training observations left. This is a
        research-design error, not a fold to silently skip.
        """
        for selected in self._combinations:
            is_test = np.isin(self._groups, selected)
            test = np.flatnonzero(is_test)
            # A candidate overlaps iff some test interval starts at/before
            # its end AND that interval (or an earlier one) ends at/after
            # its start. Sorted starts + prefix maxima give an exact union
            # overlap query without a quadratic pairwise matrix.
            latest_end = np.maximum.accumulate(self._ends[test])
            previous = np.searchsorted(self._starts[test], self._ends,
                                       side="right") - 1
            overlap = (previous >= 0) & (
                latest_end[np.maximum(previous, 0)] >= self._starts
            )
            excluded = is_test | overlap
            if self.embargo_periods:
                # Coalesce consecutive test groups into blocks. Embargo each
                # block after its latest information end, even if an event
                # extends past the last start date in the block.
                blocks = [[selected[0]]]
                for group in selected[1:]:
                    if group == blocks[-1][-1] + 1:
                        blocks[-1].append(group)
                    else:
                        blocks.append([group])
                for block in blocks:
                    last_end = self._ends[np.isin(self._groups, block)].max()
                    first = np.searchsorted(self._dates, last_end, side="right")
                    excluded |= ((self._date_index >= first)
                                 & (self._date_index < first + self.embargo_periods))
            train = np.flatnonzero(~excluded)
            if not len(train):
                raise ValueError(f"no training observations remain for groups {selected}")
            yield PurgedSplit(train, test, selected)

    def path_assignment(self):
        """Return (n_paths, n_groups) split IDs for chronological OOS paths.

        Each held-out (split, group) prediction block appears exactly once.
        For each group, assign its occurrences in split order to successive
        paths. The grouping is deterministic, not a claim of independent
        path returns. The caller must fit a fresh model per split and stitch
        only test predictions, carrying execution state chronologically.
        """
        paths = np.full((self.n_paths, self.n_groups), -1, dtype=int)
        counts = np.zeros(self.n_groups, dtype=int)
        for split_id, groups in enumerate(self._combinations):
            for group in groups:
                paths[counts[group], group] = split_id
                counts[group] += 1
        return paths

    def group_indices(self, group):
        """Positional indices for a group, for OOS path reconstruction."""
        group = _integer(group, "group", 0)
        if group >= self.n_groups:
            raise ValueError("group out of range")
        return np.flatnonzero(self._groups == group)
