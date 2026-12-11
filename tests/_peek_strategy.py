"""A strategy that loads an index's daily close itself (``test_decision_time.py``).

Loaded outside its class, by a module-level function, as the pilot's
strategies did (VIX, S&P 500 regime).
"""

import pandas as pd

import pwb.datasets as pwb_ds
from pwb.backtesting import BaseStrategy


def _index_closes():
    """The index's daily closes, loaded by the strategy's own code (outside its class)."""
    frame = pwb_ds.load_dataset("Indices-Daily-Price", symbols=["IDX"], to_usd=False)
    return pd.Series(frame["close"].to_numpy(dtype=float), index=pd.to_datetime(frame["date"]))


class _PeekAtTheClose(BaseStrategy):
    """Long when the index's daily close is above the price at the decision.

    The index closes where the stock closes: read at 15:50, the day's close
    tells the last ten minutes, which the next day's cut keeps. A strategy that
    can read it wins every day; one that reads the day before cannot.
    """

    params = (("indicator_cls", None), ("indicator_kwargs", {}), ("index_close", None))

    def __init__(self):
        super().__init__()
        self.pbar.disable = True
        self.index_close = self.p.index_close if self.p.index_close is not None else _index_closes()

    def next(self):
        super().next()
        data = self.datas[0]
        seen = self.index_close.loc[: pd.Timestamp(data.datetime.date(0))]
        if seen.empty:
            return
        up = seen.iloc[-1] > float(data.close[0]) * 1.0001
        self.order_target_percent(data, target=0.95 if up else 0.05)
