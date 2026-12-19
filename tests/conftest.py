"""Shared test set-up: nothing reaches the Hub.

The harness checks classify a bare ticker from the routes ``get_pricing``
reports, and fall back to the catalogue index for a name it did not report --
which is every name in a test, since the loader is replaced. An empty index
keeps that fallback offline; a test that needs one sets
``checks._INDEX_ROUTES`` itself.
"""

import pytest

import pwb.backtesting.checks as _checks
import pwb.datasets as _datasets

_checks._INDEX_ROUTES = {}

# The subscriber API's disk cache: never the user's own cache directory, and no
# Hub metadata request unless a test patches ``_api_file_index`` itself.
import atexit as _atexit
import os as _os
import shutil as _shutil
import tempfile as _tempfile

_API_CACHE_TMP = _tempfile.mkdtemp(prefix="pwb-test-cache-")
_atexit.register(_shutil.rmtree, _API_CACHE_TMP, True)
_os.environ["PWB_CACHE_DIR"] = _API_CACHE_TMP
_os.environ["PWB_API_HUB_INDEX"] = "0"
# The prepared-data cache is off for every test but its own
# (``test_prepared_cache.py`` turns it on in a directory of its own): the other
# tests replace the loaders, which leaves no dataset revision to key on.
_os.environ["PWB_CACHE"] = "0"
# The margin account's reference rate (``All-Daily-Rates``) is a Hub dataset: a constant
# here, so a test whose panel reports stock routes runs offline under margin="auto".
_os.environ.setdefault("PWB_MARGIN_BENCHMARK", "0.04")
# The harness pays the 3-month bill on the cash by default (0.2.15), a Hub series. Off for the
# suite, whose books assert exact cash; ``tests/test_cash_rate_default.py`` and the tests of
# ``test_cash_rate.py`` that read the default remove it and patch the series.
_os.environ["PWB_CASH_RATE"] = "none"


@pytest.fixture(autouse=True)
def _no_cached_hub_token(monkeypatch):
    """The machine's Hub login never sends a test to the Hub."""
    monkeypatch.setattr(_datasets, "get_token", lambda: None)


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "network: reaches the Hub and the PWB API; skipped unless its variables are set"
    )
