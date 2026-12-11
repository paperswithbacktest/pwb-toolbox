"""Information-driven bars with causal, bounded exponential estimates.

Based on Lopez de Prado, Advances in Financial Machine Learning (2018), ch. 2.
This variant freezes estimates at the opening of each bar, uses explicitly
supplied prior calibration and optional observed trade sides, and bounds bar
lengths. It is not a byte-compatible port of another library.
"""
from numbers import Integral

import numpy as np
import pandas as pd


def adaptive_bars(trades, *, expected_ticks, expected_buy_activity,
                  expected_sell_activity, kind="tick", mode="imbalance",
                  tick_alpha=.05, bar_alpha=.2, min_ticks=2, max_ticks=10000,
                  floor=1e-8, initial_side=0, include_partial=False):
    """Build tick/volume/notional imbalance or runs bars on one trade tape.

    The expected buy/sell activity is the unconditional contribution per
    trade (including zero on the opposite side), estimated on *prior*
    observations. At each bar open freeze E[T] times abs(E[buy]-E[sell])
    for imbalance, or E[T] times max(E[buy], E[sell]) for runs.
    The two activity estimates are updated by tick EWMA and E[T] by
    completed-bar EWMA, but updates affect only subsequent bar thresholds.
    Length bounds and a positive floor prevent threshold collapse; a bar
    closed solely by max_ticks is identified as 'cap', not a threshold hit.
    Rows are observed executions in actual order, not OHLCV bars.
    If no side column is provided, use price-change signs with carry; the
    first sign is initial_side (default unknown/zero). A side column must
    contain only -1/+1. Unfinished bars are omitted unless requested.
    """
    if not isinstance(trades, pd.DataFrame) or not isinstance(trades.index, pd.DatetimeIndex):
        raise ValueError("need a trade DataFrame with DatetimeIndex")
    if (trades.index.hasnans or not trades.index.is_monotonic_increasing
            or not {"price", "size"} <= set(trades.columns)):
        raise ValueError("need chronological trades with price and size")
    if kind not in ("tick", "volume", "dollar") or mode not in ("imbalance", "runs"):
        raise ValueError("invalid bar kind or mode")
    if any(isinstance(v, bool) or not isinstance(v, Integral)
           for v in (min_ticks, max_ticks)) or not 1 <= min_ticks <= max_ticks:
        raise ValueError("invalid length bounds")
    if (not np.isfinite([expected_ticks, expected_buy_activity,
                         expected_sell_activity, tick_alpha, bar_alpha, floor]).all()
            or expected_ticks <= 0 or min(expected_buy_activity, expected_sell_activity) < 0
            or expected_buy_activity + expected_sell_activity <= 0
            or not 0 < tick_alpha <= 1 or not 0 < bar_alpha <= 1 or floor <= 0
            or initial_side not in (-1, 0, 1)):
        raise ValueError("invalid calibration, smoothing or floor")
    p, q = (trades[c].to_numpy(dtype=float) for c in ("price", "size"))
    if not np.isfinite(p).all() or not np.isfinite(q).all() or np.any(p <= 0) or np.any(q <= 0):
        raise ValueError("need positive finite trade prices and sizes")
    with np.errstate(over="ignore"):
        notionals = p * q
    if not np.isfinite(notionals).all():
        raise ValueError("notional overflow")
    if "side" in trades:
        sides = trades["side"].to_numpy(dtype=float)
        if not np.isin(sides, [-1, 1]).all():
            raise ValueError("observed side must be -1 or +1")
    else:
        sides = np.empty(len(p), dtype=int)
        side = initial_side
        for i in range(len(p)):
            if i and p[i] != p[i-1]:
                side = 1 if p[i] > p[i-1] else -1
            sides[i] = side
    activity = {"tick": np.ones(len(p)), "volume": q, "dollar": notionals}[kind]
    fields = ["start", "end", "open", "high", "low", "close", "volume",
              "notional", "ticks", "buy_activity", "sell_activity",
              "threshold", "expected_ticks", "complete", "close_reason"]
    records = []
    et = float(np.clip(expected_ticks, min_ticks, max_ticks))
    eb, es = float(expected_buy_activity), float(expected_sell_activity)

    def limit():
        v = abs(eb-es) if mode == "imbalance" else max(eb, es)
        result = max(floor, et*v)
        if not np.isfinite(result):
            raise ValueError("adaptive threshold overflow")
        return result

    threshold = limit()
    start, buy, sell = 0, 0., 0.

    def emit(end, reason):
        part = p[start:end+1]
        volume = float(q[start:end+1].sum())
        notional = float(notionals[start:end+1].sum())
        if not np.isfinite([volume, notional, buy, sell]).all():
            raise ValueError("bar aggregate overflow")
        records.append((trades.index[start], trades.index[end], part[0],
                        part.max(), part.min(), part[-1], volume, notional,
                        end-start+1, buy, sell, threshold, et,
                        reason != "partial", reason))

    for i, (side, value) in enumerate(zip(sides, activity)):
        b = float(value) if side > 0 else 0.
        s = float(value) if side < 0 else 0.
        buy, sell = buy+b, sell+s
        eb, es = (1-tick_alpha)*eb+tick_alpha*b, (1-tick_alpha)*es+tick_alpha*s
        ticks = i-start+1
        statistic = abs(buy-sell) if mode == "imbalance" else max(buy, sell)
        hit = ticks >= min_ticks and statistic >= threshold
        if hit or ticks >= max_ticks:
            emit(i, "threshold" if hit else "cap")
            et = float(np.clip((1-bar_alpha)*et+bar_alpha*ticks, min_ticks, max_ticks))
            threshold = limit()
            start, buy, sell = i+1, 0., 0.
    if include_partial and start < len(p):
        emit(len(p)-1, "partial")
    return pd.DataFrame.from_records(records, columns=fields)
