"""Returns handling, alpha/correlation against local series, deflated Sharpe ratios."""

from math import sqrt

import numpy as np
import pandas as pd

from .errors import RegistryError

MIN_MONTHS = 36
THRESHOLD = 0.95
CLUSTER_CORRELATION = 0.9


def not_compared(reason) -> dict:
    return {"status": "not compared", "reason": reason}


def not_computed(reason) -> dict:
    return {"status": "not computed", "reason": reason}


def clean(returns) -> pd.Series:
    """A finite, date-indexed series of simple returns."""
    if isinstance(returns, pd.DataFrame) and returns.shape[1] == 1:
        returns = returns.iloc[:, 0]
    if not isinstance(returns, pd.Series) or not isinstance(returns.index, pd.DatetimeIndex):
        raise RegistryError("returns must be a pandas Series indexed by dates")
    series = returns.astype(float)
    if series.index.tz is not None:
        series.index = series.index.tz_localize(None)
    series = series.sort_index()
    if len(series) < 2 or series.index.hasnans or series.index.has_duplicates:
        raise RegistryError("returns need at least two distinct, valid dates")
    if not np.isfinite(series.values).all() or (series.values <= -1).any():
        raise RegistryError("returns must be finite and above -100%")
    _check_frequency(series.index)
    return series


def _check_frequency(index) -> None:
    """Daily or monthly, with no month missing: every figure is computed on monthly returns."""
    months = index.to_period("M")
    step = np.diff(months.asi8)
    gap = float(np.median(np.diff(index.values) / np.timedelta64(1, "D")))
    monthly_data = bool((step == 1).all())
    daily_data = bool((step <= 1).all()) and gap <= 4
    if not (monthly_data or daily_data):
        raise RegistryError("returns must be daily or monthly, with no month missing")


def monthly(series: pd.Series) -> pd.Series:
    return (1 + series).groupby(series.index.to_period("M")).prod() - 1


def _is_daily(series) -> bool:
    return float(np.median(np.diff(series.index.values) / np.timedelta64(1, "D"))) < 20


def common_months(a: pd.Series, b: pd.Series):
    """Two monthly series over their common window."""
    if _is_daily(a) and _is_daily(b):
        # Same days on both sides, so that edge months cover the same period.
        start, end = max(a.index[0], b.index[0]), min(a.index[-1], b.index[-1])
        a, b = a.loc[start:end], b.loc[start:end]
    a, b = monthly(a), monthly(b)
    index = a.index.intersection(b.index)
    return a.loc[index], b.loc[index]


def _flat(series) -> bool:
    return float(series.std(ddof=1)) < 1e-12


def correlation(a, b):
    """(correlation, months) on the common window, or (None, months)."""
    x, y = common_months(a, b)
    if len(x) < MIN_MONTHS or _flat(x) or _flat(y):
        return None, len(x)
    return float(np.corrcoef(x.values, y.values)[0, 1]), len(x)


def summary(series: pd.Series) -> dict:
    m = monthly(series)
    curve = np.concatenate([[1.0], np.cumprod(1 + series.values)])
    out = {
        "start": str(series.index[0].date()), "end": str(series.index[-1].date()),
        "months": int(len(m)),
        "annual_return": float(np.prod(1 + m.values) ** (12 / len(m)) - 1),
        "annual_volatility": float(m.std(ddof=1) * sqrt(12)) if len(m) > 1 else None,
        "max_drawdown": float(np.max(1 - curve / np.maximum.accumulate(curve))),
        "sharpe": None,
    }
    if len(m) > 1 and not _flat(m):
        out["sharpe"] = float(m.mean() / m.std(ddof=1) * sqrt(12))
    return out


def monthly_series(series: pd.Series, benchmark: pd.Series | None) -> dict:
    """The monthly returns of a run, and of its benchmark over the same months."""
    if benchmark is None:
        m, market = monthly(series), None
    else:
        m = monthly(series)
        x, y = common_months(series, benchmark)
        # Edge months cover the same days on both sides (common_months): no figure otherwise.
        market = [None if month not in y.index else round(float(y[month]), 6) for month in m.index]
    return {"start": str(m.index[0]), "returns": [round(float(v), 6) for v in m.values],
            "benchmark": market}


def stressed(name, series: pd.Series) -> dict:
    """The figures of one stress scenario, a rerun of the backtest under worse conditions."""
    full = summary(series)
    return {"name": name, **{k: full[k] for k in ("sharpe", "annual_return", "max_drawdown")}}


def against_book(series, book):
    """(comparison, monthly returns hedged of the book or None). OLS with intercept."""
    x, y = common_months(series, book)
    if len(x) < MIN_MONTHS:
        return not_compared(f"{len(x)} common months, {MIN_MONTHS} needed"), None
    if _flat(x) or _flat(y):
        return not_compared("constant returns"), None
    design = np.column_stack([np.ones(len(y)), y.values])
    coef = np.linalg.lstsq(design, x.values, rcond=None)[0]
    residual = x.values - design @ coef
    variance = float(residual @ residual) / (len(x) - 2)
    error = sqrt(variance * np.linalg.inv(design.T @ design)[0, 0])
    exact = sqrt(variance) < 1e-10
    out = {
        "status": "compared", "months": int(len(x)),
        "alpha_annual": float(coef[0] * 12), "beta": float(coef[1]),
        "alpha_t": None if exact else float(coef[0] / error),
        "correlation": float(np.corrcoef(x.values, y.values)[0, 1]),
    }
    return out, None if exact else x.values - coef[1] * y.values


def estimate(values):
    """Moments of a monthly excess return series, from the toolbox; None if it cannot."""
    try:
        from pwb.research_statistics import estimate_sharpe
    except ImportError:
        return None
    if len(values) < MIN_MONTHS:
        return None
    try:
        e = estimate_sharpe(np.asarray(values, dtype=float))
    except ValueError:
        return None
    return {"sharpe": e.sharpe, "observations": e.observations,
            "skewness": e.skewness, "kurtosis": e.kurtosis}


def deflated(moments, trials, std) -> dict:
    """``pwb.research_statistics.deflated_sharpe_ratio`` (monthly Sharpe ratios)."""
    try:
        from pwb.research_statistics import SharpeEstimate, deflated_sharpe_ratio
    except ImportError:
        return not_computed("paperswithbacktest (pwb.research_statistics) is not installed")
    if moments is None:
        return not_computed(f"needs {MIN_MONTHS} months of non-constant returns")
    try:
        value = deflated_sharpe_ratio(SharpeEstimate(**moments), float(std or 0.0), int(trials))
    except (ValueError, TypeError) as error:
        return not_computed(str(error))
    return {"status": "computed", "value": value, "trials": int(trials),
            "passes": bool(value >= THRESHOLD)}


def _expected_maximum(trials) -> float:
    """Expected best of ``trials`` null Sharpe ratios of unit dispersion; 0 without the toolbox."""
    try:
        from pwb.research_statistics import expected_maximum_sharpe
    except ImportError:
        return 0.0
    return expected_maximum_sharpe(1.0, int(trials))


def bar(sharpes, trials) -> float:
    """The Sharpe ratio to beat with this dispersion and number of trials."""
    spread = dispersion(sharpes)
    return spread * _expected_maximum(trials) if spread else 0.0


def floored(moments, std) -> float:
    """``std``, at least the sampling error of a null Sharpe ratio of this length, 1/sqrt(T)."""
    return max(std or 0.0, 1 / sqrt(moments["observations"])) if moments else 0.0


def cross_trial_std(moments, trials, sharpes, peak) -> float:
    """The dispersion to deflate with. Never under the sampling error, and never giving a lower
    bar than ``peak``, the highest one held after a logged run: near-copies narrow the observed
    dispersion, but cannot lower the bar."""
    unit = _expected_maximum(trials)
    return floored(moments, max(dispersion(sharpes) or 0.0, peak / unit if unit else 0.0))


def no_more_lenient(block, account) -> dict:
    """``block``, never above the account Deflated Sharpe ratio, and absent without it."""
    if block["status"] != "computed":
        return block
    if account["status"] != "computed":
        return not_computed("no account Deflated Sharpe ratio to hold it to")
    if block["value"] <= account["value"]:
        return block
    return dict(block, value=account["value"], passes=account["passes"], capped="account")


def dispersion(sharpes):
    return float(np.std(sharpes, ddof=1)) if len(sharpes) > 1 else None


def clusters(series: list) -> int:
    """Groups of runs linked by a monthly correlation of at least 0.9."""
    # One matrix, not one alignment per pair: the account may hold thousands of runs.
    matrix = pd.concat([monthly(s) for s in series], axis=1, ignore_index=True)
    linked = matrix.corr(min_periods=MIN_MONTHS).to_numpy() >= CLUSTER_CORRELATION
    parent = list(range(len(series)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in zip(*np.nonzero(np.tril(linked, -1))):
        parent[root(i)] = root(j)
    return len({root(i) for i in range(len(series))})
