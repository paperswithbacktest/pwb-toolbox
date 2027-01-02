"""The interest a currency or bond position earns, which a spot price leaves out.

``Forex-Daily-Price`` holds spot rates and ``Bonds-Daily-Price`` constant-maturity
yields. A backtest that holds either one books the price change only:

* a long position in a currency earns that currency's short rate and pays the
  dollar's (or, through a forward, gets ``F/S - 1``, the same thing by covered
  interest parity). The currency papers report this *excess return*, spot change
  plus interest differential, and for a carry trade the differential is most of
  the return;
* a bond earns its yield and rolls down the curve, and the bond papers report
  the return in excess of the *local* cash rate.

This module rebuilds both from the short rates of ``Bonds-Daily-Price``.

Short rates
-----------
:func:`short_rates` gives, for a currency or a country, an annualised rate in
decimals on every date, read from the first series of its list in
:data:`CURRENCY_RATE_SOURCES` / :data:`COUNTRY_RATE_SOURCES` that has a fresh
quote. The lists are not one ladder: USD, GBP, JPY, CAD, IDR and RUB go 3M, 1M,
6M, 1Y; EUR goes DE3M, DE6M, DE1Y, DE1M, then the French 3M, 1M, 6M, 1Y; BRL and
INR 3M, 6M, 1Y; and **AUD, CNY and KRW have only a 1-year yield**.

CHF, SEK, NOK, NZD, DKK, MXN, PLN, CZK, HUF and ILS have no bill yield there. Their rate
is the 3-month interbank rate of ``All-Monthly-InterestRates``, a **monthly average**
(:data:`MONTHLY_RATE_SOURCES`), see "Monthly rates" below.

Tenors therefore differ between currencies and, for one currency, over time.
A 1-year yield carries a term premium a 3-month bill does not, and that premium
enters the carry: AUD against USD is a 1-year rate against a 3-month one. Every
rate comes with the series it was read from (``source_foreign``/``source_usd``
in :func:`fx_carry_return`, ``source_local`` in :func:`bond_excess_return`,
``return_sources=True`` in :func:`short_rates`), so a caller can check the tenor
or drop what it does not want. The rate of a date is built from quotes dated on
or before it only:

1. the series' own quotes, each replaced by the median of itself and the two
   quotes before it (a one-day bad print -- BR3M at -5.01 % on 2024-05-07,
   IN3M at 3 % among 7 % in 2015, ZA3M at 2 % on 2023-10-10 -- never wins a
   median of three; a real level shift is adopted one quote later);
2. the last such value at most ``max_stale_days`` calendar days old (default 10);
3. the first source of the list that has one.

The daily quotes are market closes, published the day they are dated and never revised,
so a rate dated ``t`` is known at the close of ``t``.

Monthly rates
-------------
``All-Monthly-InterestRates`` gives one average per month, dated at the month end. Its
``known_at`` is the day the table was collected, not the day a figure came out, so the
publication is replaced by a fixed rule: **the average of month M is used from the first
day of month M+2** (:data:`PUBLICATION_LAG_MONTHS`), one full month after M has ended.
The average of January is read from 1 March. It is the latest vintage: a later revision
of an old month, if any, is in it.

* A value holds until the next month's is due, plus ``max_stale_days``. Past that, the next
  series of the list answers, or the rate is missing.
* CHF reads the overnight average before its 3-month rate starts (July 1999), from January
  1989: earlier months are noisy (0 % to 6 % from one month to the next).
* HUF reads the overnight average in the 28 months its 3-month rate lacks (2004-2007...). An
  exact zero in a 3-month average is a missing value (HUF, July 2021).
* MXN starts in January 1997. The overnight series goes back to 1975, but runs about 2.5
  points under the 3-month rate when both exist: it is another kind of rate.
* These are interbank rates, against the Treasury bill of the dollar: the bank credit
  premium (about 0.35 % a year on average in dollars since 1982) enters the carry.

Point-in-time rule of the returns
---------------------------------
A position held from the close of ``t`` to the close of ``t'`` earns the rates
known at ``t``, over ``tau = (t' - t).days / 365`` (ACT/365 for every currency).
USD, EUR and CHF money markets quote ACT/360, GBP, AUD, CAD and JPY ACT/365: the
uniform ACT/365 understates a 360-day rate by 365/360 - 1 = 1.4 % of itself,
about 7 bp a year at 5 %, and the same amount on both legs when both rates are
360-day ones. The stored yields do not say their convention, so none is guessed:

* currency (``XXXUSD``, dollars per unit of ``XXX``, ``S``):
  ``total = S'/S * (1 + r_XXX * tau) - (1 + r_USD * tau)``, the excess return of
  one dollar placed in an ``XXX`` deposit and funded at the dollar rate, which is
  also a long forward bought at ``F = S (1 + r_USD tau) / (1 + r_XXX tau)``;
  ``spot_return = S'/S - 1`` and ``carry = total - spot_return``;
* bond (constant-maturity zero of ``T`` years, yield ``y``):
  ``rolled = (1 + y)^T / (1 + y')^(T - tau) - 1`` is the return of the zero bought
  at ``t`` and sold at ``t'`` with ``T - tau`` years left, priced on the curve
  point ``T`` (no slope correction); ``excess = rolled - r_local * tau``;
  ``price_return`` is what the price series of the loader gives,
  ``(1 + y)^T / (1 + y')^T - 1``, and ``carry = excess - price_return``.

``carry`` is what a backtest that held the spot or the price must be credited
to get the paper's excess return: a position of value ``V`` at ``t`` is owed
``V * carry`` at ``t'``.

Pairs and bonds without a rate
------------------------------
No short rate exists in the catalogue for SGD, HKD, TRY, THB, MYR, PHP, TWD, COP,
CLP... (their markets have a 10-year yield at best, and a 10-year yield is not a
deposit rate: it carries the term premium). ``missing`` decides:

* ``"raise"`` (default): ``ValueError`` naming them -- nothing is substituted
  without the caller saying so;
* ``"nan"``: their ``carry`` and total are NaN, so a cross-section can drop them;
* ``"spot"``: their ``carry`` is 0, as in a backtest of the spot, and a
  :class:`CarryRateWarning` names them.

A covered currency on a date where no source is fresh (before the first quote,
after the last one, a gap of more than ``max_stale_days``) gets a NaN carry
under ``"raise"`` and ``"nan"`` and a zero carry under ``"spot"``.

Example::

    from pwb.datasets import fx_carry_return, short_rates

    r = short_rates(["USD", "JPY", "AUD"], start="2000-01-01")
    fx = fx_carry_return(["AUDUSD", "USDJPY"], start="2000-01-01", frequency="M")
    fx.pivot(index="date", columns="symbol", values="total_return")
"""

from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd

BONDS_DATASET = "Bonds-Daily-Price"
FOREX_DATASET = "Forex-Daily-Price"
MONTHLY_RATES_DATASET = "All-Monthly-InterestRates"

#: Quotes older than this many calendar days are not a rate for the date.
MAX_STALE_DAYS = 10

#: The average of month M is used from the first day of month M + this number.
PUBLICATION_LAG_MONTHS = 2

#: Day count of the accrual.
DAYS_PER_YEAR = 365.0

#: Short-rate series of ``Bonds-Daily-Price`` for each currency, in order of
#: preference. The euro reads the German bill rates (the synthetic ``EURUSD``
#: before 1999 stands for the legacy currencies, the mark first), and the French
#: 3-month rate before the German series start (1994).
CURRENCY_RATE_SOURCES = {
    "USD": ("US3M", "US1M", "US6M", "US1Y"),
    "EUR": ("DE3M", "DE6M", "DE1Y", "DE1M", "FR3M", "FR1M", "FR6M", "FR1Y"),
    "GBP": ("GB3M", "GB1M", "GB6M", "GB1Y"),
    "JPY": ("JP3M", "JP1M", "JP6M", "JP1Y"),
    "CAD": ("CA3M", "CA1M", "CA6M", "CA1Y"),
    "AUD": ("AU1Y",),
    "BRL": ("BR3M", "BR6M", "BR1Y"),
    "CNY": ("CN1Y",),
    "IDR": ("ID3M", "ID1M", "ID6M", "ID1Y"),
    "INR": ("IN3M", "IN6M", "IN1Y"),
    "KRW": ("KR1Y",),
    "RUB": ("RU3M", "RU1M", "RU6M", "RU1Y"),
    "ZAR": ("ZA3M",),
}

#: Series of ``All-Monthly-InterestRates`` for the currencies without a bill yield in
#: ``Bonds-Daily-Price``, in order of preference (see "Monthly rates" above). The
#: currencies of :data:`CURRENCY_RATE_SOURCES` do not read them.
MONTHLY_RATE_SOURCES = {
    "CHF": ("CHE_3_MONTH", "CHE_OVERNIGHT"),
    "SEK": ("SWE_3_MONTH",),
    "NOK": ("NOR_3_MONTH",),
    "NZD": ("NZL_3_MONTH",),
    "DKK": ("DNK_3_MONTH",),
    "MXN": ("MEX_3_MONTH",),
    "PLN": ("POL_3_MONTH",),
    "CZK": ("CZE_3_MONTH",),
    "HUF": ("HUN_3_MONTH", "HUN_OVERNIGHT"),
    "ILS": ("ISR_3_MONTH",),
}

#: First month read of a monthly series whose early values are not a usable rate.
MONTHLY_FIRST_MONTH = {"CHE_OVERNIGHT": "1989-01-31"}

#: Every currency with a short rate.
COVERED_CURRENCIES = tuple(sorted({**CURRENCY_RATE_SOURCES, **MONTHLY_RATE_SOURCES}))

_MONTHLY_SYMBOLS = frozenset(s for names in MONTHLY_RATE_SOURCES.values() for s in names)

#: Short-rate series for each country code of ``Bonds-Daily-Price`` (the local
#: cash rate of its bonds). A country of the euro area without a series of its
#: own falls back to the euro rate from its adoption date (:data:`EURO_ADOPTION`).
COUNTRY_RATE_SOURCES = {
    "US": CURRENCY_RATE_SOURCES["USD"],
    "GB": CURRENCY_RATE_SOURCES["GBP"],
    "JP": CURRENCY_RATE_SOURCES["JPY"],
    "CA": CURRENCY_RATE_SOURCES["CAD"],
    "AU": CURRENCY_RATE_SOURCES["AUD"],
    "BR": CURRENCY_RATE_SOURCES["BRL"],
    "CN": CURRENCY_RATE_SOURCES["CNY"],
    "ID": CURRENCY_RATE_SOURCES["IDR"],
    "IN": CURRENCY_RATE_SOURCES["INR"],
    "KR": CURRENCY_RATE_SOURCES["KRW"],
    "RU": CURRENCY_RATE_SOURCES["RUB"],
    "ZA": CURRENCY_RATE_SOURCES["ZAR"],
    "DE": ("DE3M", "DE6M", "DE1Y", "DE1M"),
    "FR": ("FR3M", "FR1M", "FR6M", "FR1Y"),
    "IT": ("IT3M", "IT1M", "IT6M", "IT1Y"),
    "ES": ("ES3M", "ES6M", "ES1Y"),
    "NL": ("NL3M", "NL6M"),
    "PT": ("PT3M", "PT1M", "PT6M", "PT1Y"),
    "GR": ("GR3M", "GR1M", "GR6M"),
}

#: Euro adoption of the countries whose bonds are in the table.
EURO_ADOPTION = {
    "DE": "1999-01-01", "FR": "1999-01-01", "IT": "1999-01-01", "ES": "1999-01-01",
    "NL": "1999-01-01", "BE": "1999-01-01", "AT": "1999-01-01", "FI": "1999-01-01",
    "IE": "1999-01-01", "PT": "1999-01-01", "GR": "2001-01-01", "SI": "2007-01-01",
    "SK": "2009-01-01", "LV": "2014-01-01", "LT": "2015-01-01", "HR": "2023-01-01",
}

_BOND_MATURITY = re.compile(r"^([A-Z]{2})(\d+)([YM])$")


class CarryRateWarning(UserWarning):
    """A position is given no interest because no short rate exists for it."""


# -- short rates ---------------------------------------------------------------


def _load(dataset, symbols, start, end, **kwargs):
    from .. import datasets as _ds  # the package, so a test can replace load_dataset

    return _ds.load_dataset(dataset, symbols=list(symbols), start=start, end=end, **kwargs)


def _padded_start(start, max_stale_days):
    if start is None:
        return None
    # the rate of the first date reads quotes up to max_stale_days before it,
    # and the median of three needs the two quotes before those
    return (pd.Timestamp(start) - pd.Timedelta(days=int(max_stale_days) + 30)).date().isoformat()


def _monthly_quotes(symbols, start, end, max_stale_days):
    """``{symbol: Series}`` of monthly averages in decimals, indexed by the day each is used from."""
    if start is not None:
        # the first date may read the month the publication lag and the tolerance reach back to
        start = pd.Timestamp(start) - pd.DateOffset(months=PUBLICATION_LAG_MONTHS + 2)
        start = (start - pd.Timedelta(days=int(max_stale_days))).date().isoformat()
    raw = _load(MONTHLY_RATES_DATASET, symbols, start, end)
    out = {}
    if raw is None or raw.empty:
        return out
    raw = raw[["symbol", "date", "rate"]].copy()
    raw["date"] = _ns_dates(raw["date"]).values
    raw["rate"] = pd.to_numeric(raw["rate"], errors="coerce")
    for sym, g in raw.dropna(subset=["rate"]).groupby("symbol"):
        s = g.drop_duplicates("date", keep="last").set_index("date")["rate"].sort_index()
        if sym in MONTHLY_FIRST_MONTH:
            s = s[s.index >= pd.Timestamp(MONTHLY_FIRST_MONTH[sym])]
        if str(sym).endswith("_3_MONTH"):
            s = s[s != 0.0]
        known = (s.index.to_period("M") + PUBLICATION_LAG_MONTHS).to_timestamp()
        s.index = pd.DatetimeIndex(known).astype("datetime64[ns]")
        if end is not None:
            s = s[s.index <= pd.Timestamp(end)]
        if len(s):
            out[str(sym)] = s / 100.0
    return out


def _quotes(symbols, start, end, max_stale_days):
    """``{symbol: Series}`` of PIT-cleaned yields in decimals, indexed by date."""
    symbols = sorted(set(symbols))
    monthly = [s for s in symbols if s in _MONTHLY_SYMBOLS]
    if monthly:
        daily = [s for s in symbols if s not in _MONTHLY_SYMBOLS]
        return {**_quotes(daily, start, end, max_stale_days),
                **_monthly_quotes(monthly, start, end, max_stale_days)}
    if not symbols:
        return {}
    raw = _load(BONDS_DATASET, symbols, _padded_start(start, max_stale_days), end,
                rate_to_price=False)
    out = {}
    if raw is None or raw.empty:
        return out
    raw = raw[["symbol", "date", "close"]].copy()
    raw["date"] = _ns_dates(raw["date"])
    raw["close"] = pd.to_numeric(raw["close"], errors="coerce")
    for sym, g in raw.dropna(subset=["close"]).groupby("symbol"):
        s = g.drop_duplicates("date", keep="last").set_index("date")["close"].sort_index()
        # median of the quote and the two before it: causal, kills one-day prints
        out[str(sym)] = s.rolling(3, min_periods=1).median() / 100.0
    return out


def _ns_dates(values):
    """Naive midnight timestamps at nanosecond resolution, whatever came in.

    ``merge_asof`` refuses keys of different resolutions (``datetime64[us]``
    against ``[ns]``), and a parquet read or a caller's frame can hand either.
    """
    d = pd.to_datetime(pd.Series(values))
    if getattr(d.dt, "tz", None) is not None:
        d = d.dt.tz_localize(None)
    return d.dt.normalize().astype("datetime64[ns]")


def _asof(series, dates, max_stale_days):
    """``series`` read on ``dates`` (last value on or before, at most N days old)."""
    if series is None or series.empty:
        return pd.Series(np.nan, index=dates)
    left = pd.DataFrame({"date": _ns_dates(dates).values})
    right = pd.DataFrame({"date": _ns_dates(series.index).values, "value": series.values})
    m = pd.merge_asof(left, right, on="date", direction="backward",
                      tolerance=pd.Timedelta(days=int(max_stale_days)))
    return pd.Series(m["value"].values, index=dates)


def _sources_for(key):
    """Rate sources for a currency (``"JPY"``) or a country code (``"JP"``)."""
    key = str(key).upper()
    if len(key) == 3:
        return CURRENCY_RATE_SOURCES.get(key) or MONTHLY_RATE_SOURCES.get(key, ())
    if len(key) == 2:
        return COUNTRY_RATE_SOURCES.get(key, ())
    raise ValueError(f"{key!r}: expected a currency (USD, JPY...) or a country code (US, JP...)")


def _rate_on(key, dates, quotes, max_stale_days):
    """``(rate, source)`` of ``key`` on ``dates``: first fresh source of its list."""
    rate = pd.Series(np.nan, index=dates, dtype="float64")
    source = pd.Series(None, index=dates, dtype="object")
    for sym in _sources_for(key):
        if sym not in quotes:
            continue
        # a monthly average stands until the next one is due
        stale = max_stale_days + 31 if sym in _MONTHLY_SYMBOLS else max_stale_days
        v = _asof(quotes[sym], dates, stale)
        fill = rate.isna() & v.notna()
        rate[fill] = v[fill]
        source[fill] = sym
    key = str(key).upper()
    if len(key) == 2 and key in EURO_ADOPTION:
        euro = _rate_on("EUR", dates, quotes, max_stale_days)
        fill = rate.isna() & (dates >= pd.Timestamp(EURO_ADOPTION[key])) & euro[0].notna()
        rate[fill] = euro[0][fill]
        source[fill] = euro[1][fill]
    return rate, source


def rates_on(keys, dates, *, max_stale_days=MAX_STALE_DAYS):
    """``{key: (rates, sources)}``: the short rate known at the close of each of ``dates``.

    What :func:`short_rates` reads, on a calendar the caller gives (the bars of a backtest).
    """
    dates = pd.DatetimeIndex(dates)
    keys = list(dict.fromkeys(str(k).upper() for k in keys))
    if not len(dates) or not keys:
        return {}
    quotes = _quotes(_needed(keys), dates[0], dates[-1], max_stale_days)
    return {k: _rate_on(k, dates, quotes, max_stale_days) for k in keys}


def _needed(keys):
    out = set()
    for key in keys:
        out.update(_sources_for(key))
        key = str(key).upper()
        if len(key) == 2 and key in EURO_ADOPTION:
            out.update(CURRENCY_RATE_SOURCES["EUR"])
    return out


def _has_sources(key):
    key = str(key).upper()
    return bool(_sources_for(key)) or (len(key) == 2 and key in EURO_ADOPTION)


def short_rates(keys, start=None, end=None, *, max_stale_days=MAX_STALE_DAYS,
                return_sources=False):
    """Annualised short rates, in decimals, known at the close of each date.

    Parameters
    ----------
    keys : str or list of str
        Currencies (``"USD"``, ``"JPY"``) or country codes of
        ``Bonds-Daily-Price`` (``"IT"``, ``"BE"``). A key without any source
        raises ``ValueError``.
    start, end : date-like, optional
        Window of the dates returned.
    max_stale_days : int
        Oldest quote accepted for a date, in calendar days (a monthly average: this many
        days after the next one is due).
    return_sources : bool
        Also return the frame of the series each value was read from.

    Returns
    -------
    DataFrame indexed by date (every date one of the sources was quoted, and every
    weekday a monthly source covers), one column per key; with ``return_sources``, ``(rates, sources)``.
    """
    keys = [keys] if isinstance(keys, str) else list(keys)
    keys = list(dict.fromkeys(str(k).upper() for k in keys))
    unknown = [k for k in keys if not _has_sources(k)]
    if unknown:
        raise ValueError(
            f"no short-rate series in {BONDS_DATASET} or {MONTHLY_RATES_DATASET} for {unknown}; "
            f"currencies covered: {list(COVERED_CURRENCIES)}, "
            f"countries: {sorted(set(COUNTRY_RATE_SOURCES) | set(EURO_ADOPTION))}")
    quotes = _quotes(_needed(keys), start, end, max_stale_days)
    dates = set()
    for sym, q in quotes.items():
        if sym in _MONTHLY_SYMBOLS:  # a rate for every weekday, not one date a month
            last = min(q.index[-1] + pd.Timedelta(days=int(max_stale_days) + 31),
                       pd.Timestamp.today().normalize())
            dates.update(pd.bdate_range(q.index[0], last))
        else:
            dates.update(q.index)
    dates = pd.DatetimeIndex(sorted(dates), name="date")
    if start is not None:
        dates = dates[dates >= pd.Timestamp(start)]
    if end is not None:
        dates = dates[dates <= pd.Timestamp(end)]
    rates, sources = {}, {}
    for k in keys:
        rates[k], sources[k] = _rate_on(k, dates, quotes, max_stale_days)
    rates = pd.DataFrame(rates, index=dates)
    if return_sources:
        return rates, pd.DataFrame(sources, index=dates)
    return rates


# -- currency positions ----------------------------------------------------------


def _currency_of(pair):
    """``"EURUSD"``/``"USDJPY"``/``"JPYUSD"``/``"JPY"`` -> ``"EUR"``/``"JPY"``/``"JPY"``/``"JPY"``."""
    name = str(pair).upper().split(".")[0]
    if len(name) == 3 and name.isalpha():
        return name
    if len(name) != 6 or not name.isalpha() or "USD" not in (name[:3], name[3:]):
        raise ValueError(f"{pair!r}: expected a pair against the dollar (EURUSD, USDJPY...)")
    return name[3:] if name[:3] == "USD" else name[:3]


def _check_missing(missing):
    if missing not in ("raise", "nan", "spot"):
        raise ValueError(f"missing={missing!r}: expected 'raise', 'nan' or 'spot'")


def _sample(frame, frequency):
    """Rows kept for the returns: every date, or the last date of each month."""
    if frequency in ("D", "daily", None):
        return frame
    if frequency in ("M", "ME", "monthly"):
        key = frame.index.to_period("M")
        return frame.groupby(key).tail(1)
    raise ValueError(f"frequency={frequency!r}: expected 'D' or 'M'")


def _apply_missing(carry, label, missing, unknown_key):
    """Carry where no rate is known, per ``missing`` (see the module docstring)."""
    gap = carry.isna()
    if missing == "spot" and gap.any():
        warnings.warn(
            f"{label}: no short rate on {int(gap.sum())} of {len(carry)} periods"
            + (" (no rate series at all)" if unknown_key else "")
            + "; carry set to 0 there (missing='spot')",
            CarryRateWarning, stacklevel=3)
        carry = carry.fillna(0.0)
    return carry


def fx_carry_return(pairs, start=None, end=None, *, frequency="D", missing="raise",
                    max_stale_days=MAX_STALE_DAYS):
    """Excess return of a long position in each currency against the dollar.

    Parameters
    ----------
    pairs : str or list of str
        Pairs against the dollar in any spelling (``"EURUSD"``, ``"USDJPY"``,
        ``"JPYUSD"``) or currency codes. The position is always *long the other
        currency, short the dollar*: ``USDJPY`` is long yen.
    start, end : date-like, optional
        Window of the spot dates (the first date of the window has no return).
    frequency : ``"D"`` or ``"M"``
        Close to close, or month-end to month-end.
    missing : ``"raise"``, ``"nan"`` or ``"spot"``
        A currency without a rate series: see the module docstring.
    max_stale_days : int
        Oldest rate quote accepted for a date.

    Returns
    -------
    DataFrame with one row per pair and date ``t'``: ``symbol`` (``XXXUSD``),
    ``spot_return``, ``carry``, ``total_return``, ``rate_foreign`` and
    ``rate_usd`` (the rates of ``t``, annualised), ``source_foreign`` and
    ``source_usd`` (the series each rate was read from: its tenor), and ``days``.
    """
    _check_missing(missing)
    pairs = [pairs] if isinstance(pairs, str) else list(pairs)
    ccys = list(dict.fromkeys(_currency_of(p) for p in pairs))
    if "USD" in ccys:
        raise ValueError("USD against itself has no excess return")
    unknown = [c for c in ccys if c not in COVERED_CURRENCIES]
    if unknown and missing == "raise":
        raise ValueError(
            f"no short rate in {BONDS_DATASET} or {MONTHLY_RATES_DATASET} for {unknown} (covered: "
            f"{list(COVERED_CURRENCIES)}); pass missing='nan' to leave their carry "
            "NaN, or missing='spot' to give them none")

    symbols = [f"{c}USD" for c in ccys]
    fx = _load(FOREX_DATASET, symbols, start, end)
    fx = fx[["symbol", "date", "close"]].copy()
    fx["date"] = _ns_dates(fx["date"]).values
    fx["close"] = pd.to_numeric(fx["close"], errors="coerce")
    fx = fx.dropna(subset=["close"])
    fx = fx[fx["close"] > 0]

    keys = ["USD"] + [c for c in ccys if c in COVERED_CURRENCIES]
    quotes = _quotes(_needed(keys), start, end, max_stale_days)

    frames = []
    for c in ccys:
        sym = f"{c}USD"
        s = fx[fx["symbol"] == sym].drop_duplicates("date", keep="last").set_index("date")["close"]
        s = _sample(s.sort_index().to_frame("close"), frequency)["close"]
        if len(s) < 2:
            continue
        dates = s.index
        r_usd, src_usd = _rate_on("USD", dates, quotes, max_stale_days)
        if c in COVERED_CURRENCIES:
            r_for, src_for = _rate_on(c, dates, quotes, max_stale_days)
        else:
            r_for = pd.Series(np.nan, index=dates)
            src_for = pd.Series(None, index=dates, dtype="object")
        growth = s.shift(-1) / s
        tau = pd.Series((dates[1:] - dates[:-1]).days.astype(float), index=dates[:-1]) / DAYS_PER_YEAR
        tau = tau.reindex(dates)
        spot = growth - 1.0
        carry = growth * r_for * tau - r_usd * tau
        carry = carry.where(spot.notna())
        carry = _apply_missing(carry.iloc[:-1], sym, missing, c not in COVERED_CURRENCIES)
        out = pd.DataFrame({
            "date": dates[1:],
            "symbol": sym,
            "spot_return": spot.iloc[:-1].values,
            "carry": carry.values,
            "rate_foreign": r_for.iloc[:-1].values,
            "rate_usd": r_usd.iloc[:-1].values,
            "source_foreign": src_for.iloc[:-1].values,
            "source_usd": src_usd.iloc[:-1].values,
            "days": (tau.iloc[:-1] * DAYS_PER_YEAR).round().astype(int).values,
        })
        out["total_return"] = out["spot_return"] + out["carry"]
        frames.append(out)
    cols = ["date", "symbol", "spot_return", "carry", "total_return", "rate_foreign",
            "rate_usd", "source_foreign", "source_usd", "days"]
    if not frames:
        return pd.DataFrame(columns=cols)
    return pd.concat(frames, ignore_index=True)[cols]


# -- bond positions ----------------------------------------------------------------


def _bond_maturity(symbol):
    m = _BOND_MATURITY.match(str(symbol).upper().split(".")[0])
    if not m:
        raise ValueError(
            f"{symbol!r}: expected a nominal constant-maturity yield (US10Y, DE3M...); "
            "real yields (US10YT) have no local real cash rate here")
    country, num, unit = m.group(1), float(m.group(2)), m.group(3)
    return country, (num if unit == "Y" else num / 12.0)


def bond_excess_return(symbols, start=None, end=None, *, frequency="D", missing="raise",
                       max_stale_days=MAX_STALE_DAYS):
    """Return of a constant-maturity zero in excess of the local cash rate.

    Parameters
    ----------
    symbols : str or list of str
        ``Bonds-Daily-Price`` nominal series (``"IT10Y"``, ``"US2Y"``).
    start, end, frequency, missing, max_stale_days
        As in :func:`fx_carry_return`; the local cash rate is the country's own
        short rate (:data:`COUNTRY_RATE_SOURCES`), else the euro rate from the
        country's adoption date.

    Returns
    -------
    DataFrame with one row per symbol and date ``t'``: ``price_return`` (the
    loader's zero price), ``rolled_return`` (the zero held from ``t`` to ``t'``),
    ``cash`` (local short rate times ``tau``), ``excess_return`` (``rolled - cash``),
    ``carry`` (``excess - price_return``, the credit owed to a backtest that held
    the price), ``yield`` and ``rate_local`` (at ``t``), ``source_local`` (the
    series of the local rate) and ``days``. Returns are
    in the bond's own currency.
    """
    _check_missing(missing)
    symbols = [symbols] if isinstance(symbols, str) else list(symbols)
    symbols = list(dict.fromkeys(str(s).upper().split(".")[0] for s in symbols))
    spec = {s: _bond_maturity(s) for s in symbols}
    countries = sorted({c for c, _ in spec.values()})
    unknown = [c for c in countries if not _has_sources(c)]
    if unknown and missing == "raise":
        raise ValueError(
            f"no local short rate in {BONDS_DATASET} for countries {unknown}; pass "
            "missing='nan' to leave their excess return NaN, or missing='spot' to "
            "subtract no cash rate")

    raw = _load(BONDS_DATASET, symbols, start, end, rate_to_price=False)
    raw = raw[["symbol", "date", "close"]].copy()
    raw["date"] = _ns_dates(raw["date"]).values
    raw["close"] = pd.to_numeric(raw["close"], errors="coerce") / 100.0
    raw = raw.dropna(subset=["close"])
    quotes = _quotes(_needed([c for c in countries if c not in unknown]), start, end,
                     max_stale_days)

    frames = []
    for sym in symbols:
        country, T = spec[sym]
        y = raw[raw["symbol"] == sym].drop_duplicates("date", keep="last").set_index("date")["close"]
        y = _sample(y.sort_index().to_frame("y"), frequency)["y"]
        if len(y) < 2:
            continue
        dates = y.index
        if country in unknown:
            r = pd.Series(np.nan, index=dates)
            src = pd.Series(None, index=dates, dtype="object")
        else:
            r, src = _rate_on(country, dates, quotes, max_stale_days)
        tau = pd.Series((dates[1:] - dates[:-1]).days.astype(float), index=dates[:-1]) / DAYS_PER_YEAR
        tau = tau.reindex(dates)
        y1 = y.shift(-1)
        price = (1.0 + y) ** T / (1.0 + y1) ** T - 1.0
        left = (T - tau).clip(lower=0.0)
        rolled = (1.0 + y) ** T / (1.0 + y1) ** left - 1.0
        cash = (r * tau).where(price.notna())
        cash = _apply_missing(cash.iloc[:-1], sym, missing, country in unknown)
        out = pd.DataFrame({
            "date": dates[1:],
            "symbol": sym,
            "price_return": price.iloc[:-1].values,
            "rolled_return": rolled.iloc[:-1].values,
            "cash": cash.values,
            "yield": y.iloc[:-1].values,
            "rate_local": r.iloc[:-1].values,
            "source_local": src.iloc[:-1].values,
            "days": (tau.iloc[:-1] * DAYS_PER_YEAR).round().astype(int).values,
        })
        out["excess_return"] = out["rolled_return"] - out["cash"]
        out["carry"] = out["excess_return"] - out["price_return"]
        frames.append(out)
    cols = ["date", "symbol", "price_return", "rolled_return", "cash", "excess_return",
            "carry", "yield", "rate_local", "source_local", "days"]
    if not frames:
        return pd.DataFrame(columns=cols)
    return pd.concat(frames, ignore_index=True)[cols]
