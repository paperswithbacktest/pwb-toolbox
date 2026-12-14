"""The short rate a Sharpe ratio is measured above, and the Sharpe ratio above it.

``sharpe_ratio`` (the catalogue's formula) divides the mean daily return by its standard
deviation and subtracts no rate unless it is given a constant one. That flatters a book with
little volatility: 3.7 %/yr at 4.4 % volatility shows about 0.84, but about 0.23 above a
2.7 % bill.
Papers report the Sharpe ratio above the bill rate, so the comparison "paper / replication"
needs it too. ``sharpe_excess`` is that Sharpe ratio, measured above the 3-month US Treasury
bill of each day.

**The series** (``load_short_rate``), in decimal per year, one value per calendar day:

- from 1981-09-01, ``yield_3_month`` of ``All-Daily-Rates`` (the 3-month constant-maturity
  Treasury yield published by the US Treasury and the Federal Reserve, bond-equivalent basis;
  within 1 bp on average of the public 3-month bill series DTB3 once that discount rate is put
  on the same basis), carried forward over days without a quote and after its last date;
- before, ``tb3ms`` of ``All-Monthly-CoreEconomicData`` (the monthly 3-month bill rate of
  FRED-MD, a secondary-market *discount* rate: about 0.1 point below the bond-equivalent
  yield on average, so the series steps up by that much at 1981-09-01; not converted, as in
  the website's series). That dataset's row dated month M holds the observation of month M-1,
  so month M's observation is read on the row dated M+1 and applied to every day of month M.
  The first month covered is January 1959.

A date before January 1959 has no rate: ``daily_short_rate`` takes the first one (2.82 %) and
warns (two catalogue strategies start earlier, in 1930 and 1949).

This is the series of the website's ``/what-works`` rule (R5x, 9 Dec. 2026), so the two give
the same figure.

**The daily rate** (``daily_short_rate``): with ``periods_per_year=252`` (daily data), rate /
252 on each weekday of the return's date and 0 on Saturdays and Sundays, so a seven-day crypto
calendar is charged the same weekday accrual as a trading-day one (a calendar with a row on
every weekday, holidays included, is charged 261/252 of the rate, 3.6 % too much). With any
other ``periods_per_year`` (monthly, weekly data), rate / ``periods_per_year`` on every
observation. The rate of the return's own date is used.

**Currency.** One rate for every book: the catalogue's NAVs are in US dollars (the harness
converts every foreign price), so the US bill is the cash a dollar investor forgoes, whatever
the markets traded.

**What it assumes.** ``r - rf`` is exact for a book whose whole NAV is at risk, or whose
cash earns the rate. Up to 0.2.14 the harness paid no interest on idle cash or short proceeds
(unless the strategy credits it itself with ``add_cash``), so a dollar-neutral book's NAV
return is already a return above the rate, and a book half in cash owes the rate on half its
capital only: pass its mean net exposure as ``exposure`` (``r - exposure * rf``; 0 gives the
raw Sharpe). Since 0.2.13 ``run_strategy(cash_rate="tbill")`` pays this same rate on the
cash, on this same accrual (``daily_short_rate``): a book wholly in cash then has an excess
return of zero, and at the default short rebate (1.0, the short proceeds earn the rate)
with no debit a NAV run that way takes the default ``exposure=1``. Since 0.2.15 that is the
default of ``run_strategy`` (``cash_rate="default"``): only a NAV run with ``cash_rate=None``
(the 0.2.14 and earlier runs), or of a strategy that credits the rate itself, needs ``exposure``.
"""

from __future__ import annotations

import warnings
from math import sqrt
from typing import Union

import numpy as np
import pandas as pd

DAILY_RATE_DATASET = "All-Daily-Rates"
DAILY_RATE_COLUMN = "yield_3_month"
DAILY_RATE_FROM = pd.Timestamp("1981-09-01")
MONTHLY_RATE_DATASET = "All-Monthly-CoreEconomicData"
MONTHLY_RATE_COLUMN = "tb3ms"

RateLike = Union[pd.Series, float, int, None]

# A rate above this, in decimal per year, is almost surely a percentage passed by mistake.
_PLAUSIBLE_MAX_RATE = 1.0


def _dates(index, what: str) -> pd.DatetimeIndex:
    """A naive, normalised DatetimeIndex; refuses an index that is not made of dates."""
    if len(index) == 0:
        return pd.DatetimeIndex([])
    if isinstance(index, pd.DatetimeIndex):
        idx = index
    else:
        values = pd.Index(index)
        if pd.api.types.is_numeric_dtype(values.dtype) or pd.api.types.is_bool_dtype(values.dtype):
            raise TypeError(f"{what} must be indexed by dates, not by {values.dtype}")
        idx = pd.DatetimeIndex(pd.to_datetime(values))
    if idx.tz is not None:
        # The date on the series' own clock: a bar stamped midnight in Tokyo is that day.
        idx = idx.tz_localize(None)
    if idx.isna().any():
        raise ValueError(f"{what} has a missing date (NaT)")
    return idx.normalize()


def build_short_rate(daily_yield: pd.Series, monthly_rows: pd.Series) -> pd.Series:
    """The short-rate series from its two sources, in decimal per year, by calendar day.

    ``daily_yield``: ``yield_3_month`` in percent, indexed by date (empty values allowed; a
    quote dated before 1981-09-01 is not used).
    ``monthly_rows``: ``tb3ms`` in percent, indexed by the *row date* of
    ``All-Monthly-CoreEconomicData`` (the row dated month M holds month M-1).
    """
    daily = pd.to_numeric(daily_yield, errors="coerce").dropna()
    daily.index = _dates(daily.index, "daily_yield")
    daily = daily[~daily.index.duplicated(keep="last")].sort_index()

    monthly = pd.to_numeric(monthly_rows, errors="coerce").dropna()
    months = _dates(monthly.index, "monthly_rows").to_period("M") - 1
    monthly = pd.Series(monthly.to_numpy(dtype=float), index=months)
    monthly = monthly.groupby(level=0).last().sort_index()

    if daily.empty and monthly.empty:
        raise ValueError("no short-rate observation in either source")
    starts, ends = [], []
    if not monthly.empty:
        starts.append(monthly.index[0].to_timestamp())
        ends.append(monthly.index[-1].to_timestamp(how="end").normalize())
    if not daily.empty:
        starts.append(daily.index[0])
        ends.append(daily.index[-1])
    days = pd.date_range(min(starts), max(ends), freq="D")

    if monthly.empty:
        early = pd.Series(np.nan, index=days)
    else:
        early = pd.Series(days.to_period("M").map(monthly), index=days, dtype=float)
    late = daily.reindex(days).ffill() if not daily.empty else pd.Series(np.nan, index=days)
    use_daily = (days >= DAILY_RATE_FROM) & late.notna().to_numpy()
    rate = pd.Series(np.where(use_daily, late.to_numpy(), early.to_numpy()), index=days)
    # A day with neither source (a month the monthly table has not reached yet, before the
    # first daily quote) takes the last known rate; only the days before the very first
    # observation, if any, take the first one.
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
    """The rate accrued on each date.

    With ``periods_per_year=252`` (daily data): annual rate / 252 on a weekday, 0 on a Saturday
    or Sunday. With any other value (monthly, weekly data): annual rate / ``periods_per_year``
    on every date.

    ``short_rate``: a series in decimal per year indexed by date (carried forward to each
    date), a constant in decimal per year, or ``None`` to read ``load_short_rate()``. A date
    before the series' first value takes that first value, with a warning.
    """
    idx = _dates(dates, "dates")
    if short_rate is None:
        short_rate = load_short_rate()
    if isinstance(short_rate, pd.Series):
        s = pd.to_numeric(short_rate, errors="coerce").dropna()
        s.index = _dates(s.index, "short_rate")
        s = s[~s.index.duplicated(keep="last")].sort_index()
        if s.empty:
            raise ValueError("short_rate is empty")
        pos = s.index.searchsorted(idx, side="right") - 1
        if (pos < 0).any():
            warnings.warn(
                f"{int((pos < 0).sum())} date(s) before the short rate's first value "
                f"({s.index[0].date()}): that first value is used for them",
                stacklevel=3,
            )
        annual = s.to_numpy(dtype=float)[np.clip(pos, 0, len(s) - 1)]
    else:
        annual = np.full(len(idx), float(short_rate))
    if np.nanmax(np.abs(annual), initial=0.0) > _PLAUSIBLE_MAX_RATE:
        warnings.warn("short rate above 100 %/yr: rates are in decimal (0.04), not percent (4.0)",
                      stacklevel=3)
    if periods_per_year != 252:
        return annual / periods_per_year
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
    return from one price to the next, ``rf_t`` the short rate of ``t`` from
    ``daily_short_rate``. ``exposure`` is the share of the NAV the rate is owed on (1 for a
    fully invested book or a NAV run with ``run_strategy(cash_rate="tbill")`` at the
    default short rebate, the mean net
    exposure for a book partly in cash, 0 for a dollar-neutral book whose idle cash earns
    nothing in the harness).

    ``prices`` must be a Series indexed by dates (a time-zone-aware index is read on its own
    clock).
    Missing prices are dropped first (the move across a gap is one return), the series is
    sorted by date, and a duplicated date raises. A return from a price at or below zero is
    skipped. Returns 0.0 for fewer than two prices or a (numerically) constant excess return,
    as ``sharpe_ratio``.
    """
    if not isinstance(prices, pd.Series):
        raise TypeError("prices must be a pandas Series indexed by date")
    exposure = float(exposure)
    if not np.isfinite(exposure):
        raise ValueError("exposure must be a finite number")
    values = pd.to_numeric(prices, errors="coerce")
    values.index = _dates(prices.index, "prices")
    values = values[np.isfinite(values.to_numpy(dtype=float))].sort_index()
    if values.index.duplicated().any():
        raise ValueError("prices has duplicated dates")
    p = values.to_numpy(dtype=float)
    if len(p) < 2:
        return 0.0
    prev, cur = p[:-1], p[1:]
    keep = prev > 0
    if not keep.any():
        return 0.0
    rets = cur[keep] / prev[keep] - 1
    rf = daily_short_rate(values.index[1:][keep], short_rate, periods_per_year)
    x = rets - exposure * rf
    mean = x.mean()
    var = ((x - mean) ** 2).mean()
    # A constant excess return leaves rounding noise, not risk.
    if var <= 1e-30 * max(1.0, mean * mean):
        return 0.0
    return float(mean / sqrt(var) * sqrt(periods_per_year))
