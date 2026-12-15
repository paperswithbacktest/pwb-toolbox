"""The margin account of ``run_strategy`` (``margin=``, Tradewind's ``set_margin``).

* "auto" picks Reg T for a panel of US stocks and ETFs only, the cash account otherwise;
* under Reg T a purchase the cash cannot fund at the open is financed and pays interest at
  the benchmark plus IB's spread, instead of being refused;
* a debit under Reg T is a loan, not an underfunded run: no re-run at a smaller scale;
* a run the cash account never refuses is the same run under Reg T, bit for bit.
"""

import unittest

import numpy as np

import pwb.engine as pwb_engine
from pwb.backtesting import BaseStrategy
from pwb.backtesting import backtest_engine as be

from _synthetic import offline, panel, walk


class _Harnessed(BaseStrategy):
    params = (("indicator_cls", None), ("indicator_kwargs", {}))

    def __init__(self):
        super().__init__()
        self.pbar.disable = True


class Hold(_Harnessed):
    """``weight`` of the NAV in each name, set on the first bar and every ``every`` bars."""

    params = (("weight", 0.495), ("every", 10))

    def next(self):
        super().next()
        if len(self) % self.p.every == 1:
            for d in self.datas:
                self.order_target_percent(d, self.p.weight)


def _run(prices, strategy_cls=Hold, **kwargs):
    strategy_kwargs = kwargs.pop("strategy_kwargs", {})
    with offline(prices):
        return be.run_strategy(
            indicator_cls=None,
            indicator_kwargs={},
            strategy_cls=strategy_cls,
            strategy_kwargs=strategy_kwargs,
            symbols=list(prices.columns.levels[0]),
            start_date="2020-01-01",
            cash=100_000.0,
            broker_kwargs={"commission": 0.0},
            **kwargs,
        )


def _gapping(n=80):
    """Two names whose opens are 2 % above the previous close on the bars the orders fill."""
    rng = np.random.default_rng(5)
    closes = {name: walk(rng, 100.0, 0.0004, 0.01, n) for name in ("A", "B")}
    opens = {}
    for name, close in closes.items():
        open_ = np.concatenate([[close[0]], close[:-1]])
        open_[np.arange(n) % 10 == 1] *= 1.02
        opens[name] = open_
    return panel(closes, opens=opens)


@unittest.skipIf(pwb_engine.name() != "tradewind", "the margin account is Tradewind's")
class MarginAccountTest(unittest.TestCase):
    def test_auto_reads_the_datasets(self):
        stocks = {"AAPL": "paperswithbacktest/Stocks-Daily-Price", "SPY": "ETFs-Daily-Price"}
        self.assertEqual(be._margin_account("auto", stocks), "reg_t")
        crypto = dict(stocks, BTC="paperswithbacktest/Cryptocurrencies-Daily-Price")
        self.assertEqual(be._margin_account("auto", crypto), "cash")
        self.assertEqual(be._margin_account("auto", {}), "cash")
        self.assertEqual(be._margin_account("reg_t", crypto), "reg_t")
        self.assertEqual(be._margin_account("cash", stocks), "cash")
        with self.assertRaises(ValueError):
            be._margin_account("portfolio", stocks)

    def test_a_gap_at_the_open_is_financed_not_refused(self):
        prices = _gapping()
        cash = _run(prices, margin="cash")
        # the cash account refuses the second buy at the open and re-runs at a cushion
        self.assertGreater(cash.run_report["funding_as_published"]["margin_fill"], 0)
        self.assertEqual(cash.run_report["attempts"], 2)
        # since 0.2.11 the block says whether orders reached the broker (``cash_flows``)
        self.assertEqual(cash.run_report["margin"], {"account": "cash", "status": "checked"})
        regt = _run(prices, margin="reg_t", margin_benchmark=0.05)
        margin = regt.run_report["margin"]
        self.assertEqual(regt.funding_audit["margin"], 0)
        self.assertEqual(margin["account"], "reg_t")
        self.assertEqual(margin["refusals"], {"reg_t_limit": 0})
        self.assertGreater(margin["financed_orders"], 0)
        self.assertGreater(margin["max_debit"], 0)
        self.assertGreater(margin["interest"], 0)
        self.assertGreater(margin["days_in_margin"], 0)
        # no cushion re-run: the debit is a loan
        self.assertEqual(regt.run_report["attempts"], 1)

    def test_a_leveraged_book_is_financed_within_reg_t(self):
        prices = _gapping()
        # 170 % long on purpose: the archive's rule (the paper rule cuts it to the NAV)
        regt = _run(prices, margin="reg_t", margin_benchmark=0.0, strategy_kwargs={"weight": 0.85},
                    exposure_rule="legacy")
        report = regt.run_report
        self.assertEqual(report["margin"]["refusals"], {"reg_t_limit": 0})
        self.assertFalse(report["underfunded"])
        self.assertEqual(report["attempts"], 1)
        self.assertGreater(report["margin"]["max_debit"], 0.5 * 100_000)

    def test_beyond_reg_t_is_refused(self):
        prices = _gapping()
        regt = _run(prices, margin="reg_t", margin_benchmark=0.0, deleverage=False,
                    strategy_kwargs={"weight": 1.3}, exposure_rule="legacy")
        self.assertGreater(regt.run_report["margin"]["refusals"]["reg_t_limit"], 0)

    def test_a_run_the_cash_never_refuses_is_the_same_run(self):
        rng = np.random.default_rng(9)
        n = 120
        prices = panel({name: walk(rng, 50.0, 0.0003, 0.012, n) for name in ("A", "B", "C")})
        cash = _run(prices, margin="cash", strategy_kwargs={"weight": 0.3})
        regt = _run(prices, margin="reg_t", margin_benchmark=0.05, strategy_kwargs={"weight": 0.3})
        self.assertEqual(cash.funding_audit["margin"], 0)
        self.assertEqual(regt.run_report["margin"]["max_debit"], 0.0)
        self.assertEqual([r["value"] for r in cash.log_data], [r["value"] for r in regt.log_data])
        self.assertEqual(cash.funding_audit, regt.funding_audit)


if __name__ == "__main__":
    unittest.main()
