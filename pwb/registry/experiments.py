"""Push a series of monthly returns as a numbered version of an experiment.

    from pwb import registry

    registry.push_returns("PAA tactical allocation", monthly_returns, commit="e322ab7")

The series is private to the account and becomes the next version (v1, v2...) of the experiment
named by its title; the same series sent again is the same version. The site refuses it until
its ``EXPERIMENT_SHEETS`` switch is on (a 404). Returns are never printed or put in an error.

``returns``: a pandas Series of simple monthly returns (0.012 is 1.2 %) indexed by date, or a
list of ``(date, value)`` pairs. At least 24 consecutive months. ``unit="total"`` (default): the
simple total return of each month. ``unit="excess"``: already above cash, which is how this
registry stores a run's series; the page takes no rate off, and adds the 3-month bill rate back
only to draw a total return against the S&P 500.

``from_run(run_id)`` reads a run's series, its commit and its name from the local journal.
"""

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd

from . import gitinfo, journal, sync
from .errors import RegistryError

PATH = "/api/v1/me/experiments/versions"
BENCHMARKS = ("SPY", "QQQ", "IWM", "EFA", "EEM", "AGG", "TLT", "GLD")
UNITS = ("total", "excess")


def url() -> str:
    """The site's versions route: the same ``PWB_API_URL`` as the registry, HTTPS only."""
    registry_url = sync.endpoint()  # validates PWB_API_URL
    parts = urlsplit(registry_url)
    return f"{parts.scheme}://{parts.netloc}{PATH}"


def _pairs(returns):
    """[[ 'YYYY-MM', value ], ...] from a Series or a list of pairs; the values are not checked here."""
    if hasattr(returns, "items") and hasattr(returns, "index"):
        index = returns.index
        if not hasattr(index, "strftime"):
            raise RegistryError("returns must be indexed by date")
        return [[stamp.strftime("%Y-%m"), float(value)] for stamp, value in zip(index, returns.to_numpy())]
    try:
        return [[str(date)[:10], float(value)] for date, value in returns]
    except (TypeError, ValueError):
        raise RegistryError("returns must be a Series or a list of (date, value) pairs") from None


def _commit(commit):
    if commit is not None:
        return str(commit).strip().lower()
    try:
        return gitinfo.head(Path.cwd())[:7]
    except Exception:  # not a repository: the site needs a hash
        raise RegistryError("commit is required outside a git repository") from None


def from_run(run_id: str) -> dict:
    """What the local journal holds of a run: ``returns`` (monthly, above cash), ``commit``, ``label``.

    Nothing is sent; the series are the registry's own, in excess of cash, so push them with
    ``unit="excess"``. ``run_id`` may be a prefix of at least 6 characters.
    """
    run_id = str(run_id).strip().lower()
    if len(run_id) < 6:
        raise RegistryError("run_id must be at least 6 characters")
    entries = journal.snapshot()
    declared = [e for e in entries if e.get("type") == "declaration" and str(e.get("run_id", "")).startswith(run_id)]
    results = [e for e in entries if e.get("type") == "result" and str(e.get("run_id", "")).startswith(run_id)]
    if len({e["run_id"] for e in declared + results}) > 1:
        raise RegistryError("run_id matches several runs: give more characters")
    if not results:
        raise RegistryError("no result for this run in the local journal")
    series = results[-1].get("series") or {}
    values, start = series.get("returns"), series.get("start")
    if not values or not start:
        raise RegistryError("this run has no stored series (send.series was off)")
    index = pd.period_range(start=start, periods=len(values), freq="M").to_timestamp(how="end").normalize()
    returns = pd.Series([float(v) for v in values], index=index)
    head = declared[-1] if declared else {}
    return {"returns": returns, "commit": head.get("commit"), "label": head.get("name"), "run_id": results[-1]["run_id"]}


def push_returns(experiment, returns, *, commit=None, benchmark="SPY", label=None, setting=None,
                 untried=0, experiment_file=None, unit="total", timeout=sync.TIMEOUT) -> dict:
    """Send the series; returns the site's answer (``version``, ``status``, ``period``, ...)."""
    if benchmark not in BENCHMARKS:
        raise RegistryError(f"benchmark must be one of {', '.join(BENCHMARKS)}")
    if unit not in UNITS:
        raise RegistryError(f"unit must be one of {', '.join(UNITS)}")
    body = {"experiment": experiment, "commit": _commit(commit), "returns": _pairs(returns),
            "benchmark": benchmark, "untried": int(untried), "unit": unit}
    for key, value in (("label", label), ("setting", setting), ("experiment_file", experiment_file)):
        if value is not None:
            body[key] = value
    key = sync._key()
    request = urllib.request.Request(
        url(), data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json", "x-api-key": key,
                 "User-Agent": "paperswithbacktest-registry"})
    try:
        with sync._open(request, timeout) as response:
            return json.loads(response.read(65536))
    except urllib.error.HTTPError as error:
        try:
            message = str(json.loads(error.read(4096))["error"])
        except Exception:
            message = ""
        message = " ".join(message.replace(key, "***").split())[:200]
        if error.code == 404:
            message = "the site does not accept experiment versions yet (switched off)"
        elif error.code == 401 or message == "Forbidden":
            message = "the API key was refused (use your account's main key)"
        raise RegistryError(f"{error.code}: {message}") from None
    except Exception as error:  # an exception's text may quote headers or the body: its type is enough
        raise RegistryError(f"could not reach the site ({type(error).__name__})") from None


def summary(answer) -> str:
    period = answer.get("period") or {}
    note = "already pushed" if answer.get("status") == "exists" else "pushed"
    text = (f"{answer.get('experiment')}: version {answer.get('version')} {note} "
            f"({answer.get('points')} months, {period.get('start')} to {period.get('end')})")
    if answer.get("unit") == "excess":
        text += ", above cash"
    return text + "".join(f"\nwarning: {w}" for w in answer.get("warnings", []))
