"""``run_strategy(..., futures=[...])``: a card in the standard shape trading gold contracts.

Synthetic Futures-Daily-Price tables and cost table, no download. Run in a subprocess on
Tradewind (the engine is bound when ``pwb.backtesting`` is imported). Skipped
unless ``tradewind.futures`` with liquid cycles is importable.
"""

import importlib.util
import json
import os
import subprocess
import sys

import pytest

SCRIPT = r"""
import json
import numpy as np
import pandas as pd
import pwb.backtesting as pwb_bt
from pwb.backtesting import commission as cm
from pwb.datasets import futures as fds

# Gold: February and April are in the cycle (G J M Q V Z), March is a serial month that
# trades more than February from the start -- a roll on every listed month would hold it.
days = pd.bdate_range("2020-01-02", "2020-04-30")
specs = (("GCG20", "2020-02-26", 2, 1500.0), ("GCH20", "2020-03-27", 3, 1501.0),
         ("GCJ20", "2020-04-28", 4, 1502.0), ("GCM20", "2020-06-26", 6, 1503.0))
rows = []
for sym, ltd, month, base in specs:
    for i, d in enumerate(days):
        if d > pd.Timestamp(ltd):
            continue
        px = base + i
        vol = {"GCG20": 5000 if i < 20 else 100, "GCH20": 1000, "GCJ20": 50 if i < 20 else 9000,
               "GCM20": 10 if i < 60 else 20000}[sym]
        rows.append(dict(date=d, root="GC", symbol=sym, delivery_year=2020, delivery_month=month,
                         first_trade_date=pd.Timestamp("2019-01-02"), last_trade_date=pd.Timestamp(ltd),
                         multiplier=100.0, tick_size=0.1, exchange="COMEX", venue="XCEC", currency="USD",
                         open=px, high=px + 1, low=px - 1, close=px, settlement=px, volume=vol,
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
cm._FUTURES_CACHE = {"GC": {2019: 2e-4, 2021: 4e-4}}      # 2020 absent: the later of the nearest


class Card(pwb_bt.BaseStrategy):
    params = (("indicator_cls", None), ("indicator_kwargs", {}), ("weight", 0.5))

    def __init__(self):
        super().__init__()
        self.sma = pwb_bt.bt.indicators.SMA(self.datas[0].close, period=3)
        self.sizes = []

    def next(self):
        super().next()
        gold = self.getdatabyname("GC")
        if len(self) == 5:
            self.order_target_percent(gold, self.p.weight)
        if len(self) == 70:
            self.close(gold)
        self.sizes.append(self.getposition(gold).size)


s = pwb_bt.run_strategy(None, {}, Card, {}, [], "1990-01-01", 1_000_000.0, futures=["GC"])
fills = []
for roller in s.rollers.values():
    for r in roller.rolls:
        fills.append([r.old, r.new])
closes = pwb_bt.futures_signal_closes(["GC"], "1990-01-01")
feed = s.getdatabyname("GC")
print(json.dumps({
    "signal_matches_feed": bool(np.allclose(
        closes["GC"].to_numpy(),
        pd.Series(feed.close.array[:len(feed)],
                  index=[pwb_bt.bt.num2date(x).date() for x in feed.datetime.array[:len(feed)]])
        .reindex([d.date() for d in closes.index]).to_numpy())),
    "names": [d._name for d in s.datas],
    "rolls": fills,
    "sizes": s.sizes,
    "first": s.log_data[0]["date"],
    "fees": s.futures_fees, "roll_fees": s.roll_fees, "forced": s.forced_closes,
    "report": s.run_report["futures"],
    "positions": s.get_latest_positions(),
}))
"""


def _tradewind_has_cycles():
    if importlib.util.find_spec("tradewind") is None:
        return False
    try:
        from tradewind.futures import LIQUID_CYCLES  # noqa: F401
    except ImportError:
        return False
    return True


@pytest.mark.skipif(not _tradewind_has_cycles(), reason="needs tradewind.futures with liquid cycles")
def test_a_standard_card_trades_contracts_through_run_strategy():
    env = dict(os.environ, PWB_ENGINE="tradewind", PWB_BACKTEST_ENGINE="tradewind", PWB_CHECKS="0")
    out = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, env=env, timeout=120)
    assert out.returncode == 0, out.stderr[-3000:]
    res = json.loads(out.stdout.strip().splitlines()[-1])
    # the card sees one feed per root, never the contracts
    assert res["names"] == ["GC"]
    assert res["signal_matches_feed"]          # futures_signal_closes is the root feed
    assert res["first"] == "2020-01-06"          # the SMA(3) is ready on the third session
    # 0.5 x 1e6 / (1506 x 100) = 3.3 -> 3 contracts, decided on bar 5 and held through the rolls
    assert max(res["sizes"]) == 3 and res["sizes"][-1] == 0
    # rolled on volume through the cycle only: February -> April -> June, never March
    assert res["rolls"] == [["GCG20", "GCJ20"], ["GCJ20", "GCM20"]]
    assert res["forced"] == 0 and res["report"]["forced_closes"] == []
    # every fill pays the half-spread of 2021 (nearest year to 2020, the later one) on its notional
    assert res["roll_fees"] > 0 and res["fees"] > res["roll_fees"]
    first_buy = 3 * 1506.0 * 100 * 4e-4
    assert res["fees"] == pytest.approx(res["report"]["fees"]["GC"])
    assert res["fees"] > first_buy
    assert res["report"]["contracts"] == {"GC": 4} and res["report"]["rolls"] == {"GC": 2}
    assert res["positions"] == {"GC": 0}


INTEREST_SCRIPT = SCRIPT.split("s = pwb_bt.run_strategy(")[0] + r"""
def navs(rate):
    s = pwb_bt.run_strategy(None, {}, Card, {}, [], "1990-01-01", 1_000_000.0, futures=["GC"], cash_rate=rate)
    return s, [row["value"] for row in s.log_data], max(s.sizes)

bare, without, size0 = navs(None)
paid, with_rate, size1 = navs(0.0504)
print(json.dumps({"without": without, "with": with_rate, "sizes": [size0, size1],
                  "off": bare.run_report["cash_interest"], "on": paid.run_report["cash_interest"]}))
"""


@pytest.mark.skipif(not _tradewind_has_cycles(), reason="needs tradewind.futures with liquid cycles")
def test_the_cash_of_a_futures_account_earns_the_rate():
    env = dict(os.environ, PWB_ENGINE="tradewind", PWB_BACKTEST_ENGINE="tradewind", PWB_CHECKS="0")
    out = subprocess.run([sys.executable, "-c", INTEREST_SCRIPT], capture_output=True, text=True, env=env, timeout=120)
    assert out.returncode == 0, out.stderr[-3000:]
    res = json.loads(out.stdout.strip().splitlines()[-1])
    assert res["sizes"] == [3, 3]       # the same contracts, so the same trading profit
    assert res["off"] is None
    # each close: the money of the previous one earns 0.0504 / 252, margins included
    # nothing before the first fill, then
    moved = next(i for i, v in enumerate(res["without"]) if v != 1_000_000.0)
    assert res["with"][:moved + 1] == res["without"][:moved + 1]
    nav = res["with"][moved]
    for before, after, expected in zip(res["without"][moved:], res["without"][moved + 1:], res["with"][moved + 1:]):
        nav = nav * (1 + 0.0002) + after - before
        assert expected == pytest.approx(nav, abs=0.05)
    assert res["on"]["total"] > 10_000 and res["on"]["rate"] == "constant"


FROZEN_SCRIPT = SCRIPT.split("class Card(")[0] + r"""
import warnings
from pwb.backtesting import futures_run

# the other symbol is quoted a quarter longer than the futures, past the June contract's last day
later = pd.bdate_range("2020-01-02", "2020-07-31")
pivot = pd.concat({"SPY": pd.DataFrame({f: 300.0 for f in ("open", "high", "low", "close", "volume")}, index=later)},
                  axis=1)
futures_run._other_pivot = lambda *a, **k: pivot


class Holder(pwb_bt.BaseStrategy):
    params = (("indicator_cls", None), ("indicator_kwargs", {}))

    def next(self):
        super().next()
        if len(self) == 5:
            self.order_target_percent(self.getdatabyname("GC"), 0.5)
        self.held = self.getposition(self.getdatabyname("GC")).size


with warnings.catch_warnings(record=True) as seen:
    warnings.simplefilter("always")
    s = pwb_bt.run_strategy(None, {}, Holder, {}, ["SPY"], "1990-01-01", 1_000_000.0, futures=["GC"])
print(json.dumps({"last": str(s.log_data[-1]["date"])[:10], "held": s.held,
                  "warned": [str(w.message) for w in seen if "futures prices end" in str(w.message)]}))
"""


@pytest.mark.skipif(not _tradewind_has_cycles(), reason="needs tradewind.futures with liquid cycles")
def test_a_mixed_run_stops_at_the_last_futures_price():
    env = dict(os.environ, PWB_ENGINE="tradewind", PWB_BACKTEST_ENGINE="tradewind", PWB_CHECKS="0")
    out = subprocess.run([sys.executable, "-c", FROZEN_SCRIPT], capture_output=True, text=True, env=env, timeout=120)
    assert out.returncode == 0, out.stderr[-3000:]
    res = json.loads(out.stdout.strip().splitlines()[-1])
    # used to raise FutureExpiryError on 2020-06-26, the June contract having no price since April
    assert res["last"] == "2020-04-30" and res["held"] == 3
    assert len(res["warned"]) == 1 and "2020-04-30" in res["warned"][0]


RANKS_SCRIPT = r"""
import json
import pandas as pd
import pwb.backtesting as pwb_bt
from pwb.backtesting import commission as cm
from pwb.datasets import futures as fds

# Crude: a contract every month (CL rolls through every month); the front trades most, so
# the rule rolls a rank five days before its last trading date
days = pd.bdate_range("2020-01-02", "2020-04-30")
specs = (("CLG20", "2020-01-21", 2, 60.0), ("CLH20", "2020-02-20", 3, 61.0), ("CLJ20", "2020-03-20", 4, 62.0),
         ("CLK20", "2020-04-21", 5, 63.0), ("CLM20", "2020-05-19", 6, 64.0), ("CLN20", "2020-06-22", 7, 65.0))
rows = []
for n, (sym, ltd, month, base) in enumerate(specs):
    for i, d in enumerate(days):
        if d > pd.Timestamp(ltd):
            continue
        px = base + 0.1 * i
        rows.append(dict(date=d, root="CL", symbol=sym, delivery_year=2020, delivery_month=month,
                         first_trade_date=pd.Timestamp("2019-01-02"), last_trade_date=pd.Timestamp(ltd),
                         multiplier=1000.0, tick_size=0.01, exchange="NYMEX", venue="XNYM", currency="USD",
                         open=px, high=px + 1, low=px - 1, close=px, settlement=px, volume=10000 - 1000 * n,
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
cm._FUTURES_CACHE = {"CL": {2020: 1e-4}}


class Spread(pwb_bt.BaseStrategy):
    params = (("indicator_cls", None), ("indicator_kwargs", {}))

    def __init__(self):
        super().__init__()
        self.sizes = []

    def next(self):
        super().next()
        near, far = self.getdatabyname("CL"), self.getdatabyname("CL_2")
        if len(self) == 3:
            self.order_target_size(near, 2)      # long the first month, short the second
            self.order_target_size(far, -2)
        if len(self) == 70:
            self.close(near)
            self.close(far)
        self.sizes.append([self.getposition(near).size, self.getposition(far).size])


s = pwb_bt.run_strategy(None, {}, Spread, {}, [], "1990-01-01", 1_000_000.0,
                        futures=[{"root": "CL", "ranks": (1, 2)}])
roller = s.rollers["CL"]
closes = pwb_bt.futures_signal_closes([{"root": "CL", "ranks": (1, 2)}], "1990-01-01")
print(json.dumps({
    "names": [d._name for d in s.datas],
    "rolls": [[r.leg, r.old, r.new, r.quantity] for r in roller.rolls],
    "sizes": s.sizes,
    "forced": s.forced_closes,
    "report": s.run_report["futures"],
    "signal_columns": list(closes.columns),
    "far_above_near": bool((closes["CL_2"] > closes["CL"]).all()),
}))
"""


@pytest.mark.skipif(not _tradewind_has_cycles(), reason="needs tradewind.futures with liquid cycles")
def test_a_root_held_in_two_ranks_at_once():
    from tradewind.futures import RollOnVolume

    if "rank" not in getattr(RollOnVolume, "__dataclass_fields__", {}):
        pytest.skip("needs tradewind.futures rank rules (spec/09 § 11)")
    env = dict(os.environ, PWB_ENGINE="tradewind", PWB_BACKTEST_ENGINE="tradewind", PWB_CHECKS="0")
    out = subprocess.run([sys.executable, "-c", RANKS_SCRIPT], capture_output=True, text=True, env=env,
                         timeout=120)
    assert out.returncode == 0, out.stderr[-3000:]
    res = json.loads(out.stdout.strip().splitlines()[-1])
    # one feed per rank: the root's name for rank 1, "CL_2" for rank 2
    assert res["names"] == ["CL", "CL_2"]
    assert res["signal_columns"] == ["CL", "CL_2"] and res["far_above_near"]
    # both ranks held at once, each as asked, and flat at the end
    assert [2, -2] in res["sizes"] and res["sizes"][-1] == [0, 0]
    # each rank rolled at every front roll, five days before the front's last trading date
    rolls = res["rolls"]
    assert [r[:3] for r in rolls[:2]] == [[1, "CLG20", "CLH20"], [2, "CLH20", "CLJ20"]]
    assert [r[:3] for r in rolls if r[0] == 1] == [[1, "CLG20", "CLH20"], [1, "CLH20", "CLJ20"],
                                                   [1, "CLJ20", "CLK20"]]
    assert res["forced"] == 0
    assert res["report"]["ranks"] == {"CL": [1, 2]}
