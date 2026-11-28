"""``run_strategy(..., futures=[...])``: a card in the standard shape trading gold contracts.

Synthetic Futures-Daily-Price tables and cost table, no download. Run in a subprocess on
Tradewind (the engine is bound when ``pwb_toolbox.backtesting`` is imported). Skipped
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
import pwb_toolbox.backtesting as pwb_bt
from pwb_toolbox.backtesting import commission as cm
from pwb_toolbox.datasets import futures as fds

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
    env = dict(os.environ, PWB_BACKTEST_ENGINE="tradewind", PWB_CHECKS="0")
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
