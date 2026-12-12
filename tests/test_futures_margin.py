"""Futures margins on ``run_strategy(..., futures=[...])`` (0.2.11).

0.2.10 posted no margin unless ``futures_options["margins"]`` named one: a card asking
for 20x its equity in gold held it (16.9x its NAV, sharpefix5b), nothing refused, and
the run report had no funding, margin or borrow block. Synthetic tables, run in a
subprocess on Tradewind as ``tests/test_futures_run.py``.
"""

import importlib.util
import json
import os
import subprocess
import sys

import pytest

SCRIPT = r"""
import json, sys
import numpy as np
import pandas as pd
import pwb.backtesting as pwb_bt
from pwb.backtesting import commission as cm
from pwb.datasets import futures as fds

args = json.loads(sys.argv[1])
days = pd.bdate_range("2020-01-02", "2020-06-30")
specs = (("GCJ20", "2020-04-28", 4, 1500.0), ("GCM20", "2020-06-26", 6, 1502.0),
         ("GCQ20", "2020-08-27", 8, 1504.0))
rng = np.random.default_rng(7)
steps = np.cumprod(1 + 0.01 * rng.standard_normal(len(days)))
rows = []
for sym, ltd, month, base in specs:
    for i, d in enumerate(days):
        if d > pd.Timestamp(ltd):
            continue
        px = round(base * steps[i], 1)
        vol = {"GCJ20": 9000 if i < 50 else 10, "GCM20": 10 if i < 50 else (9000 if i < 100 else 10),
               "GCQ20": 10 if i < 100 else 9000}[sym]
        rows.append(dict(date=d, root="GC", symbol=sym, delivery_year=2020, delivery_month=month,
                         first_trade_date=pd.Timestamp("2019-01-02"), last_trade_date=pd.Timestamp(ltd),
                         multiplier=100.0, tick_size=0.1, exchange="COMEX", venue="XCEC", currency="USD",
                         open=px, high=px, low=px, close=px, settlement=px, volume=vol,
                         settlement_suspect=False))
daily = pd.DataFrame(rows)
cont = daily.drop_duplicates("symbol").assign(rank=1, rolled=False)
tables = {"daily": daily, "continuous": cont, "contracts": cont}

def read(table, use_hf=False, start=None, end=None):
    df = tables[table].copy()
    if "date" in df and start is not None:
        df = df[df["date"] >= pd.Timestamp(start)]
    return df

fds._read_table = read
cm._FUTURES_CACHE = {"GC": {2020: 1e-4}}
LEV = float(args["lev"])
PNL = float(args.get("add_cash", 0.0))


class Big(pwb_bt.BaseStrategy):
    params = (("indicator_cls", None), ("indicator_kwargs", {}))

    def next(self):
        super().next()
        self.order_target_value(self.getdatabyname("GC"), target=LEV * self.broker.getvalue())
        if PNL:
            self.broker.add_cash(PNL)
            self.broker.add_cash(-1.0, kind="cost")


try:
    s = pwb_bt.run_strategy(None, {}, Big, {}, [], "2020-01-01", 1_000_000.0, futures=["GC"],
                            futures_options=args.get("options") or {})
except ValueError as exc:
    print(json.dumps({"error": str(exc)}))
    raise SystemExit(0)
rr = s.run_report
print(json.dumps({
    "keys": sorted(rr),
    "funding": rr["funding"], "margin": rr["margin"], "borrow": rr["borrow"],
    "cash_flows": rr["cash_flows"], "same_book": rr["same_book"],
    "nav": [p["value"] for p in s.log_data],
}, default=str))
"""


def _tradewind_has_cycles():
    if importlib.util.find_spec("tradewind") is None:
        return False
    try:
        from tradewind.futures import LIQUID_CYCLES  # noqa: F401
    except ImportError:
        return False
    return True


def _run(**args):
    env = dict(os.environ, PWB_ENGINE="tradewind", PWB_BACKTEST_ENGINE="tradewind", PWB_CHECKS="0")
    out = subprocess.run([sys.executable, "-c", SCRIPT, json.dumps(args)], capture_output=True,
                         text=True, env=env, timeout=180)
    assert out.returncode == 0, out.stderr[-3000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


pytestmark = pytest.mark.skipif(not _tradewind_has_cycles(),
                                reason="needs tradewind.futures with liquid cycles")


def test_a_20x_gold_book_is_refused_by_the_default_margin():
    res = _run(lev=20.0)
    margin = res["margin"]
    assert margin["account"] == "futures"
    assert margin["rules"]["GC"]["rule"] == "rate" and margin["rules"]["GC"]["margin_rate"] == 0.10
    # 10 % of the notional per contract: the cash margins at most ~10x the NAV
    # a 20x order asks twice the cash in margin: refused whole, as a broker does
    assert margin["refusals"]["initial_margin"] > 0
    assert margin["max_gross_notional_to_nav"] < 11.0
    assert margin["max_initial_margin_to_nav"] <= 1.05
    assert res["funding"]["submitted"] > 0 and res["funding"]["status"] == "checked"
    # the same-book control reads the borrow block first
    assert res["borrow"]["total"] == 0.0
    assert res["same_book"]["points"] == len(res["nav"])


def test_a_3x_book_posts_its_margin_and_reports_it():
    res = _run(lev=3.0)
    margin = res["margin"]
    assert margin["refusals"]["initial_margin"] == 0
    assert 2.5 < margin["max_gross_notional_to_nav"] < 3.6
    # fixed per contract at its first settlement: its share of the NAV drifts with price and P&L
    assert 0.25 < margin["max_initial_margin_to_nav"] < 0.5
    assert margin["max_initial_margin"] > 0 and margin["max_initial_margin_date"]


def test_margins_zero_is_the_old_unlimited_book():
    res = _run(lev=20.0, options={"margins": 0})
    assert res["margin"]["rules"]["GC"]["rule"] == "none"
    assert res["margin"]["refusals"]["initial_margin"] == 0
    assert res["margin"]["max_gross_notional_to_nav"] > 15.0


def test_no_margin_and_no_rate_refuses_to_run():
    res = _run(lev=1.0, options={"margin_rate": None})
    assert "no margin" in res["error"]


def test_a_book_the_margin_does_not_bind_is_unchanged():
    margined = _run(lev=1.0)
    unmargined = _run(lev=1.0, options={"margins": 0})
    assert margined["margin"]["refusals"]["initial_margin"] == 0
    assert margined["margin"]["margin_calls"] == 0
    assert margined["nav"] == unmargined["nav"]


def test_add_cash_on_the_futures_path_is_counted():
    res = _run(lev=1.0, add_cash=10.0)
    flows = res["cash_flows"]
    n = len(res["nav"])
    assert flows["flows"] == 2 * n
    assert flows["costs"]["flows"] == n and flows["costs"]["total"] == pytest.approx(n)
    # the last bar's cost never reached the NAV
    assert res["same_book"]["add_cash_costs"] == pytest.approx(n - 1)


def test_a_rate_per_root_replaces_the_default():
    res = _run(lev=3.0, options={"margin_rate": {"GC": 0.5}})
    assert res["margin"]["rules"]["GC"]["margin_rate"] == 0.5
    # 3x at 50 % asks 150 % of the equity in margin: refused
    assert res["margin"]["refusals"]["initial_margin"] > 0


def test_the_default_table_margins_the_volatile_roots_higher():
    from pwb.backtesting import futures_run

    assert futures_run.DEFAULT_MARGIN_RATE == 0.10
    assert futures_run.DEFAULT_MARGIN_RATES["BTC"] == futures_run.DEFAULT_MARGIN_RATES["VX"] == 0.40


def test_a_partial_rate_mapping_keeps_the_other_defaults():
    from pwb.backtesting import futures_run

    assert futures_run._root_rate({"GC": 0.05}, "GC") == 0.05
    # naming GC does not drop bitcoin to 10 %
    assert futures_run._root_rate({"GC": 0.05}, "BTC") == 0.40
    assert futures_run._root_rate({"GC": 0.05}, "CL") == 0.10
    assert futures_run._root_rate(0.2, "BTC") == 0.2


def test_a_contract_is_margined_at_the_day_it_enters_the_traded_ranks():
    import types

    import pandas as pd

    from pwb.backtesting import futures_run

    table = pd.DataFrame({
        "symbol": ["XA"] * 3 + ["XB"] * 3,
        "date": list(pd.to_datetime(["2020-01-02", "2020-06-01", "2020-12-01"])) * 2,
        "close": [300.0, 100.0, 100.0, 90.0, 95.0, 100.0],
    })
    contracts = [types.SimpleNamespace(symbol="XA"), types.SimpleNamespace(symbol="XB")]
    chain = types.SimpleNamespace(contracts=contracts)
    # no entry dates: the first settlement (a contract listed long before it trades)
    futures_run._margin_by_rate(chain, table, 10.0, 0.1, 0.9)
    assert contracts[0].initial_margin == pytest.approx(0.1 * 300.0 * 10.0)
    # with the day the contract enters the traded ranks: the price of that day
    futures_run._margin_by_rate(chain, table, 10.0, 0.1, 0.9, {"XA": pd.Timestamp("2020-06-01")})
    assert contracts[0].initial_margin == pytest.approx(0.1 * 100.0 * 10.0)
    assert contracts[0].maintenance_margin == pytest.approx(0.9 * 0.1 * 100.0 * 10.0)
    # XB has no entry date: its first settlement
    assert contracts[1].initial_margin == pytest.approx(0.1 * 90.0 * 10.0)
