"""Push a series of monthly returns as a numbered version of an experiment.

    from pwb import registry

    registry.push_returns("PAA tactical allocation", monthly_returns, commit="e322ab7")

The series is private to the account and becomes the next version (v1, v2...) of the experiment
named by its title; the same series sent again is the same version. The site refuses it until
its ``EXPERIMENT_SHEETS`` switch is on (a 404). Returns are never printed or put in an error.

``returns``: a pandas Series of simple monthly TOTAL returns (0.012 is 1.2 %) indexed by date,
or a list of ``(date, value)`` pairs. At least 24 consecutive months.
"""

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

from . import gitinfo, sync
from .errors import RegistryError

PATH = "/api/v1/me/experiments/versions"
BENCHMARKS = ("SPY", "QQQ", "IWM", "EFA", "EEM", "AGG", "TLT", "GLD")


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


def push_returns(experiment, returns, *, commit=None, benchmark="SPY", label=None, setting=None,
                 untried=0, experiment_file=None, timeout=sync.TIMEOUT) -> dict:
    """Send the series; returns the site's answer (``version``, ``status``, ``period``, ...)."""
    if benchmark not in BENCHMARKS:
        raise RegistryError(f"benchmark must be one of {', '.join(BENCHMARKS)}")
    body = {"experiment": experiment, "commit": _commit(commit), "returns": _pairs(returns),
            "benchmark": benchmark, "untried": int(untried)}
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
    return text + "".join(f"\nwarning: {w}" for w in answer.get("warnings", []))
