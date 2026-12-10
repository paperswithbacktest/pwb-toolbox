"""The showcase strategy gives the same NAV through a showcase key as through the Hub.

To the bit: the daily NAV, the final positions and the run report (costs and
checks, the check timestamp aside). It is what makes "backtest the showcase
locally for free" true -- a free account's key reads filtered rows
(``/v1/data/{dataset}/rows``), a subscriber's token reads the Hub, and both must
produce the catalogue's figures.

Network test, run before every release; skipped unless these are set:

- ``PWB_SHOWCASE_STRATEGY``: path to the showcase ``strategy.py``;
- ``HF_ACCESS_TOKEN``: the Hub route;
- ``PWB_SHOWCASE_API_KEY``: a ``datasets:showcase`` key;
- ``PWB_API_URL`` (optional): another API origin (a local data-api).

Each route runs in a fresh process with its own cache directory, so nothing is
shared between them but the code.

    PWB_SHOWCASE_STRATEGY=... PWB_SHOWCASE_API_KEY=pwbd_... python -m pytest -m network tests/test_showcase_parity.py
"""

import json
import os
import subprocess
import sys
import tempfile

import pytest

pytestmark = pytest.mark.network

HERE = os.path.dirname(os.path.abspath(__file__))
STRATEGY = os.getenv("PWB_SHOWCASE_STRATEGY")
SHOWCASE_KEY = os.getenv("PWB_SHOWCASE_API_KEY")
HF_TOKEN = os.getenv("HF_ACCESS_TOKEN")

needs = pytest.mark.skipif(
    not (STRATEGY and SHOWCASE_KEY and HF_TOKEN),
    reason="set PWB_SHOWCASE_STRATEGY, PWB_SHOWCASE_API_KEY and HF_ACCESS_TOKEN",
)


def _run(route, workdir):
    env = {k: v for k, v in os.environ.items() if k not in ("PWB_API_KEY", "HF_ACCESS_TOKEN")}
    env.update({"PWB_CACHE": "0", "PWB_CACHE_DIR": os.path.join(workdir, f"cache-{route}"),
                "TQDM_DISABLE": "1", "PWB_API_HUB_INDEX": "0"})
    if route == "hub":
        env["HF_ACCESS_TOKEN"] = HF_TOKEN
    else:
        # No Hub token: a rows read that fell back to the Hub would fail, not hide.
        env["PWB_API_KEY"] = SHOWCASE_KEY
        env["HF_HUB_OFFLINE"] = "1"
    out = os.path.join(workdir, f"{route}.json")
    proc = subprocess.run(
        [sys.executable, os.path.join(HERE, "_showcase_run.py"), STRATEGY, out],
        cwd=workdir, env=env, capture_output=True, text=True, timeout=3600,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    with open(out, encoding="utf-8") as fh:
        result = json.load(fh)
    checks = (result.get("run_report") or {}).get("checks")
    if isinstance(checks, dict):
        checks.pop("computedAt", None)
    return result, proc.stdout


@needs
def test_the_showcase_nav_is_identical_through_rows_and_through_the_hub():
    with tempfile.TemporaryDirectory(prefix="pwb-showcase-parity-") as workdir:
        hub, _ = _run("hub", workdir)
        rows, stdout = _run("rows", workdir)
    assert "rows downloaded" in stdout or "rows from the local cache" in stdout, "the rows route was not used"
    assert len(hub["log_data"]) > 1000
    assert rows["log_data"] == hub["log_data"]  # values compared as repr(float): to the bit
    assert rows["positions"] == hub["positions"]
    assert rows.get("run_report") == hub.get("run_report")
