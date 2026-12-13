"""The short rate a Sharpe ratio is measured above, and the Sharpe ratio above it.

``sharpe_ratio`` (the catalogue's formula) divides the mean daily return by its standard
deviation and subtracts no rate unless it is given a constant one. That flatters a book with
little volatility: 3.7 %/yr at 4.4 % volatility shows 0.81, but 0.22 above Treasury bills.
Papers report the Sharpe ratio above the bill rate, so the comparison "paper / replication"
needs it too. ``sharpe_excess`` is that Sharpe ratio, measured above the 3-month US Treasury
bill of each day.

**The series** (``load_short_rate``), in decimal per year, one value per calendar day:

- from 1981-09-01, ``yield_3_month`` of ``All-Daily-Rates`` (the 3-month constant-maturity
  Treasury yield published by the US Treasury and the Federal Reserve, bond-equivalent basis;
  within 1 bp on average of the public 3-month bill series DTB3 once that discount rate is put
  on the same basis), carried forward over days without a quote and after its last date;
- before, ``tb3ms`` of ``All-Monthly-CoreEconomicData`` (the monthly 3-month bill rate of
  FRED-MD). That dataset's row dated month M holds the observation of month M-1, so month M's
  observation is read on the row dated M+1 and applied to every day of month M;
- before February 1959, the first monthly observation.

This is the series of the website's ``/what-works`` rule (R5x, 9 Dec. 2026), so the two give
the same figure.

**The daily rate** (``daily_short_rate``): rate / ``periods_per_year`` on each weekday of the
return's date, 0 on Saturdays and Sundays (a seven-day crypto calendar accrues the bill on
weekdays only, as a bill does). The rate of the return's own date is used.

**Currency.** One rate for every book: the catalogue's NAVs are in US dollars (the harness
converts every foreign price), so the US bill is the cash a dollar investor forgoes, whatever
the markets traded.

**What it assumes.** ``r - rf`` is exact for a book whose whole NAV is at risk. The harness
pays no interest on idle cash or short proceeds (unless the strategy credits it itself with
``add_cash``), so a dollar-neutral book's NAV return is already a return above the rate, and
a book half in cash owes the rate on half its capital only: pass its mean net exposure as
``exposure`` (``r - exposure * rf``; 0 gives the raw Sharpe).
"""

from __future__ import annotations

from math import sqrt
from typing import Optional, Union

import numpy as np
import pandas as pd

DAILY_RATE_DATASET = "All-Daily-Rates"
DAILY_RATE_COLUMN = "yield_3_month"
DAILY_RATE_FROM = pd.Timestamp("1981-09-01")
MONTHLY_RATE_DATASET = "All-Monthly-CoreEconomicData"
MONTHLY_RATE_COLUMN = "tb3ms"

RateLike = Union[pd.Series, float, int, None]


def build_short_rate(daily_yield: pd.Series, monthly_rows: pd.Series) -> pd.Series:
    """The short-rate series from its two sources, in decimal per year, by calendar day.

    ``daily_yield``: ``yield_3_month`` in percent, indexed by date (empty values allowed).
    ``monthly_rows``: ``tb3ms`` in percent, indexed by the *row date* of
    ``All-Monthly-CoreEconomicData`` (the row dated month M holds month M-1).
    """
    daily = pd.to_numeric(daily_yield, errors="coerce").dropna()
    daily.index = pd.DatetimeIndex(pd.to_datetime(daily.index)).normalize()
    daily = daily[~daily.index.duplicated(keep="last")].sort_index()

    monthly = pd.to_numeric(monthly_rows, errors="coerce").dropna()
    months = pd.DatetimeIndex(pd.to_datetime(monthly.index)).to_period("M") - 1
    monthly = pd.Series(monthly.to_numpy(dtype=float), index=months)
    monthly = monthly.groupby(level=0).last().sort_index()

    if daily.empty and monthly.empty:
        raise ValueError("no short-rate observation in either source")
    starts = []
    if not monthly.empty:
        starts.append(monthly.index[0].to_timestamp())
    if not daily.empty:
        starts.append(daily.index[0])
    first = min(starts)
    ends = [first]
    if not daily.empty:
        ends.append(daily.index[-1])
    if not monthly.empty:
        ends.append(monthly.index[-1].to_timestamp(how="end").normalize())
    days = pd.date_range(first, max(ends), freq="D")

    if monthly.empty:
        early = pd.Series(np.nan, index=days)
    else:
        early = pd.Series(days.to_period("M").map(monthly), index=days, dtype=float)
    late = daily.reindex(days).ffill() if not daily.empty else pd.Series(np.nan, index=days)
    use_daily = (days >= DAILY_RATE_FROM) & late.notna().to_numpy()
    rate = pd.Series(np.where(use_daily, late.to_numpy(), early.to_numpy()), index=days)
    # A day with neither source (a month the monthly table has not reached yet, before the
    # first daily quote): the last known rate, else the first one.
    return (rate.ffill().bfill() / 100).rename("short_rate")


def load_short_rate() -> pd.Series:
    """The 3-month US Treasury bill rate, decimal per year, one value per calendar day.

    Reads ``yield_3_month`` of ``All-Daily-Rates`` and ``tb3ms`` of
    ``All-Monthly-CoreEconomicData`` (see the module docstring for how they are joined).
    """
    from pwb import datasets as pwb_ds

    d = pwb_ds.load_dataset(DAILY_RATE_DATASET, columns=["date", DAILY_RATE_COLUMN])
    daily = pd.Series(d[DAILY_RATE_COLUMN].to_numpy(), index=pd.to_datetime(d["date"]))
    m = pwb_ds.load_dataset(MONTHLY_RATE_DATASET, columns=["datetime", MONTHLY_RATE_COLUMN])
    monthly = pd.Series(m[MONTHLY_RATE_COLUMN].to_numpy(), index=pd.to_datetime(m["datetime"]))
    return build_short_rate(daily, monthly)


def daily_short_rate(
    dates,
    short_rate: RateLike = None,
    periods_per_year: int = 252,
) -> np.ndarray:
    """The rate accrued on each date: annual rate / ``periods_per_year`` on a weekday, 0 on a
    Saturday or Sunday.

    ``short_rate``: a series in decimal per year indexed by date (carried forward to each
    date; a date before its first value takes the first value), a constant in decimal per
    year, or ``None`` to read ``load_short_rate()``.
    """
    idx = pd.DatetimeIndex(pd.to_datetime(dates)).normalize()
    if short_rate is None:
        short_rate = load_short_rate()
    if isinstance(short_rate, pd.Series):
        s = pd.to_numeric(short_rate, errors="coerce").dropna()
        s.index = pd.DatetimeIndex(pd.to_datetime(s.index)).normalize()
        s = s[~s.index.duplicated(keep="last")].sort_index()
        if s.empty:
            raise ValueError("short_rate is empty")
        pos = s.index.searchsorted(idx, side="right") - 1
        annual = s.to_numpy(dtype=float)[np.clip(pos, 0, len(s) - 1)]
    else:
        annual = np.full(len(idx), float(short_rate))
    weekday = np.asarray(idx.dayofweek < 5)
    return np.where(weekday, annual / periods_per_year, 0.0)


def sharpe_excess(
    prices: "pd.Series",
    short_rate: RateLike = None,
    periods_per_year: int = 252,
    exposure: float = 1.0,
) -> float:
    """Annualised Sharpe ratio above the short rate of a price (NAV) series.

    The catalogue's formula applied to ``x_t = r_t - exposure * rf_t``: mean of ``x`` over its
    population standard deviation, times ``sqrt(periods_per_year)``. ``r_t`` is the simple
    return of day ``t``, ``rf_t`` the short rate of that day from ``daily_short_rate``.
    ``prices`` must be indexed by date. ``exposure`` is the share of the NAV the rate is owed
    on (1 for a fully invested book, the mean net exposure for a book partly in cash, 0 for a
    dollar-neutral book whose idle cash earns nothing in the harness).

    Returns 0.0 for fewer than two prices or a constant excess return, as ``sharpe_ratio``.
    """
    if not isinstance(prices, pd.Series):
        raise TypeError("prices must be a pandas Series indexed by date")
    dates = pd.DatetimeIndex(pd.to_datetime(prices.index))
    p = pd.to_numeric(prices, errors="coerce").to_numpy(dtype=float)
    if len(p) < 2:
        return 0.0
    prev, cur = p[:-1], p[1:]
    keep = (prev > 0) & np.isfinite(cur)
    if not keep.any():
        return 0.0
    rets = cur[keep] / prev[keep] - 1
    rf = daily_short_rate(dates[1:][keep], short_rate, periods_per_year)
    x = rets - float(exposure) * rf
    mean = x.mean()
    var = ((x - mean) ** 2).mean()
    if var == 0:
        return 0.0
    return float(mean / sqrt(var) * sqrt(periods_per_year))
