"""``data.volume`` carries the volume of the bar, and nothing else moves.

Up to 0.2.3 ``run_strategy`` loaded its panel with ``fields=["open", "high",
"low", "close"]``: every feed read ``data.volume`` as NaN, on both engines,
and a strategy sizing, screening or computing an Amihud ratio on it computed
on NaN. The panel now carries the volume. The volume is only *read*: neither
engine's default broker caps a fill on it (backtrader's ``filler`` is None,
Tradewind's default fill model is ``NextBarFillModel``), and the costs are the
half-spread of the symbol and year. So a strategy that does not read the
volume gets the same fills and the same NAV, to the last bit.
"""

import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd

import pwb.datasets as pwb_ds
from pwb.backtesting import BaseStrategy
from pwb.backtesting import backtest_engine as be
from pwb.datasets import PIT_UNIVERSES
from pwb.datasets import pit_universe

from _synthetic import offline, panel, walk

N = 120


def with_volume(prices: pd.DataFrame, volumes: dict) -> pd.DataFrame:
    """``prices`` with a ``volume`` column for each symbol of ``volumes``; NaN where the close is."""
    frames = {}
    for symbol in prices.columns.get_level_values(0).unique():
        frame = prices[symbol].copy()
        if symbol in volumes:
            volume = np.asarray(volumes[symbol], dtype=float).copy()
            volume[frame["close"].isna().to_numpy()] = np.nan  # an absent row has no volume
            frame["volume"] = volume
        frames[symbol] = frame
    out = pd.concat(frames, axis=1)
    out.columns.names = [None, None]
    return out


def _closes():
    rng = np.random.default_rng(11)
    return {
        "AAA": walk(rng, 50.0, 0.0004, 0.015, N),
        "BBB": walk(rng, 80.0, 0.0002, 0.012, N),
        # a series without volume in its dataset
        "EURUSD": walk(rng, 1.10, 0.0, 0.004, N),
    }


def _volumes():
    rng = np.random.default_rng(12)
    return {
        "AAA": rng.integers(1_000, 50_000, N).astype(float),
        "BBB": rng.integers(1_000, 50_000, N).astype(float),
    }


def _pricing(symbol, repo, fields, volume=None, drop=()):
    """``get_pricing`` on three rows of ``symbol`` routed to ``repo``, offline."""
    rows = pd.DataFrame({
        "date": pd.bdate_range("2020-01-01", periods=3),
        "symbol": symbol,
        "open": [1.1, 1.2, 1.3], "high": [1.1, 1.2, 1.3],
        "low": [1.1, 1.2, 1.3], "close": [1.1, 1.2, 1.3],
    })
    if volume is not None:
        rows["volume"] = volume
    rows = rows.drop(columns=list(drop))
    universe = pd.DataFrame({"symbol": [symbol], "repo_id": [f"paperswithbacktest/{repo}"]})

    def load(repo_id, symbols=None, **kwargs):
        return universe.copy() if repo_id == "Universe-Daily-Price" else rows.copy()

    get_pricing = getattr(pwb_ds.get_pricing, "__wrapped__", pwb_ds.get_pricing)
    with mock.patch.object(pwb_ds, "load_dataset", load), \
            mock.patch.object(pwb_ds, "_load_for_pricing", lambda *a, **k: rows.copy()), \
            mock.patch.object(pwb_ds, "_bare_symbol_routes",
                              lambda u: {symbol: f"paperswithbacktest/{repo}"}), \
            mock.patch.object(pwb_ds, "_arbitrated_symbols", lambda u: set()), \
            mock.patch.object(pwb_ds, "_dated_names", lambda u: {}):
        return get_pricing([symbol], fields=fields, start_date="2020-01-01", end_date="2020-12-31")


class ReadVolume(BaseStrategy):
    """Records ``data.volume[0]`` of every feed on every bar; trades nothing."""

    params = (("indicator_cls", None), ("indicator_kwargs", {}))

    def __init__(self):
        super().__init__()
        self.pbar.disable = True
        self.volumes = {}

    def next(self):
        super().next()
        today = pd.Timestamp(self.datas[0].datetime.date(0))
        self.volumes[today] = {d._name: d.volume[0] for d in self.datas}


class Rotate(BaseStrategy):
    """Every 5 bars, 90 % into the two names by 5-bar return, sized in shares.

    Reads no volume. The sizes are large against the fixture's volume (a few
    shares a bar on the "thin" panel), so a volume cap would bind at once.
    """

    params = (("indicator_cls", None), ("indicator_kwargs", {}))

    def __init__(self):
        super().__init__()
        self.pbar.disable = True
        self.navs = []
        self.fills = []

    def notify_order(self, order):
        if order.status == order.Completed:
            self.fills.append(
                (order.data._name, order.data.datetime.date(0), order.executed.size,
                 order.executed.price, order.executed.comm)
            )
        elif order.status == order.Partial:
            self.fills.append(("PARTIAL", order.data._name, order.executed.size))

    def next(self):
        super().next()
        self.navs.append(self.broker.getvalue())
        if len(self) < 6 or len(self) % 5:
            return
        moves = {d._name: d.close[0] / d.close[-5] - 1.0 for d in self.datas}
        picks = sorted(moves, key=moves.get, reverse=True)[:2]
        value = self.broker.getvalue()
        for d in self.datas:
            target = 0.45 * value / d.close[0] if d._name in picks else 0.0
            self.order_target_size(d, int(target))


def _run(prices, strategy_cls, **kwargs):
    kwargs.setdefault("broker_kwargs", {"commission": 0.001})
    with offline(prices):
        return be.run_strategy(
            indicator_cls=None,
            indicator_kwargs={},
            strategy_cls=strategy_cls,
            strategy_kwargs={},
            symbols=kwargs.pop("symbols", list(prices.columns.get_level_values(0).unique())),
            start_date="2020-01-01",
            cash=1_000_000.0,
            **kwargs,
        )


class LoadsVolumeTest(unittest.TestCase):
    def test_run_strategy_asks_for_the_volume(self):
        prices = panel(_closes())
        asked = {}

        def fake(*args, **kwargs):
            asked.update(kwargs)
            return prices.copy()

        with mock.patch.object(pwb_ds, "get_pricing", fake):
            be.run_strategy(
                indicator_cls=None, indicator_kwargs={}, strategy_cls=ReadVolume,
                strategy_kwargs={}, symbols=["AAA", "BBB", "EURUSD"],
                start_date="2020-01-01", cash=100_000.0,
                broker_kwargs={"commission": 0.0},
            )
        self.assertIn("volume", asked["fields"])

    def test_get_pricing_returns_nan_for_a_field_no_dataset_has(self):
        """A forex-only panel asked for volume: no KeyError, no volume column, no warning."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = _pricing("EURUSD", "Forex-Daily-Price", ["open", "high", "low", "close", "volume"])
        self.assertEqual(sorted(out["EURUSD"].columns), ["close", "high", "low", "open"])
        self.assertEqual(list(out[("EURUSD", "close")]), [1.1, 1.2, 1.3])


class MissingFieldWarningTest(unittest.TestCase):
    """A field no loaded dataset provides is NaN, and says so -- unless it is expected."""

    FIELDS = ["open", "high", "low", "close", "volume"]

    def test_volume_missing_from_a_stock_dataset_warns(self):
        with self.assertWarns(UserWarning) as caught:
            out = _pricing("AAA", "Stocks-Daily-Price", self.FIELDS)
        message = str(caught.warning)
        self.assertIn("'volume'", message)
        self.assertIn("Stocks-Daily-Price", message)
        self.assertIn("close", message)  # the fields that are there
        self.assertNotIn("volume", list(out["AAA"].columns))

    def test_volume_missing_from_known_volumeless_datasets_is_silent(self):
        for repo in sorted(pwb_ds.VOLUMELESS_PRICE_DATASETS):
            with self.subTest(repo=repo), warnings.catch_warnings():
                warnings.simplefilter("error")
                _pricing("XYZ", repo, self.FIELDS)

    def test_another_missing_field_warns_even_on_those_datasets(self):
        with self.assertWarns(UserWarning) as caught:
            _pricing("EURUSD", "Forex-Daily-Price", ["close", "open"], drop=("open",))
        self.assertIn("'open'", str(caught.warning))

    def test_a_field_that_is_there_is_silent(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = _pricing("AAA", "Stocks-Daily-Price", self.FIELDS, volume=[10.0, 20.0, 30.0])
        self.assertEqual(list(out[("AAA", "volume")]), [10.0, 20.0, 30.0])


class VolumeOnTheFeedTest(unittest.TestCase):
    def setUp(self):
        closes = _closes()
        closes["AAA"][40:43] = np.nan  # a three-session hole
        self.volumes = _volumes()
        self.volumes["BBB"][70] = np.nan  # a real bar whose source has no volume
        self.prices = with_volume(panel(closes), self.volumes)
        self.strategy = _run(self.prices, ReadVolume)
        self.days = self.prices.index

    def test_a_stock_reads_its_volume(self):
        for i in (0, 10, 39, 43, 100, N - 1):
            got = self.strategy.volumes[self.days[i]]
            self.assertEqual(got["AAA"], self.volumes["AAA"][i])
            self.assertEqual(got["BBB"], self.volumes["BBB"][i])

    def test_no_stock_bar_reads_nan(self):
        for day, row in self.strategy.volumes.items():
            self.assertFalse(np.isnan(row["AAA"]), day)
            if day != self.days[70]:
                self.assertFalse(np.isnan(row["BBB"]), day)

    def test_a_missing_volume_on_a_real_bar_is_not_forward_filled(self):
        self.assertTrue(np.isnan(self.strategy.volumes[self.days[70]]["BBB"]))
        self.assertEqual(self.strategy.volumes[self.days[71]]["BBB"], self.volumes["BBB"][71])

    def test_a_filled_bar_has_zero_volume_not_the_last_one(self):
        for i in (40, 41, 42):
            self.assertEqual(self.strategy.volumes[self.days[i]]["AAA"], 0.0)
        self.assertEqual(self.strategy.volumes[self.days[40]]["BBB"], self.volumes["BBB"][40])

    def test_a_series_without_volume_reads_nan_and_runs(self):
        self.assertTrue(all(np.isnan(row["EURUSD"]) for row in self.strategy.volumes.values()))


class LeadingBarsTest(unittest.TestCase):
    """A name listed late: NaN before its first bar ("nan"), zero under "bfill"."""

    def setUp(self):
        closes = _closes()
        closes["BBB"][:30] = np.nan
        self.volumes = _volumes()
        self.prices = with_volume(panel(closes), self.volumes)
        self.days = self.prices.index

    def test_nan_before_the_first_bar(self):
        strategy = _run(self.prices, ReadVolume, leading_fill="nan")
        self.assertTrue(np.isnan(strategy.volumes[self.days[29]]["BBB"]))
        self.assertEqual(strategy.volumes[self.days[30]]["BBB"], self.volumes["BBB"][30])

    def test_bfill_does_not_copy_the_first_volume_backwards(self):
        strategy = _run(self.prices, ReadVolume, leading_fill="bfill")
        self.assertEqual(strategy.volumes[self.days[0]]["BBB"], 0.0)
        self.assertEqual(strategy.volumes[self.days[29]]["BBB"], 0.0)
        self.assertEqual(strategy.volumes[self.days[30]]["BBB"], self.volumes["BBB"][30])


class OutsideTheUniverseTest(unittest.TestCase):
    """A name outside its point-in-time universe trades nothing there: volume zero."""

    OUT = (50, 80)

    def setUp(self):
        closes = _closes()
        del closes["EURUSD"]
        self.volumes = _volumes()
        self.key = PIT_UNIVERSES["sp500"]
        self.saved = pit_universe._cache.get(self.key)

    def tearDown(self):
        if self.saved is None:
            pit_universe._cache.pop(self.key, None)
        else:
            pit_universe._cache[self.key] = self.saved

    def _universe(self, days):
        rows = []
        for i, day in enumerate(days):
            for rank, symbol in enumerate(("AAA", "BBB"), start=1):
                if symbol == "BBB" and self.OUT[0] <= i < self.OUT[1]:
                    continue
                rows.append((day, symbol, rank))
        return pd.DataFrame(rows, columns=["date", "symbol", "rank"])

    def _check(self, pit_exit, cut_rows):
        closes = _closes()
        del closes["EURUSD"]
        if cut_rows:  # "liquidate": get_pricing drops the rows outside
            closes["BBB"][self.OUT[0]:self.OUT[1]] = np.nan
        prices = with_volume(panel(closes), self.volumes)
        pit_universe._cache[self.key] = self._universe(prices.index)
        strategy = _run(prices, ReadVolume, symbols=["sp500"], pit_exit=pit_exit)
        days = prices.index
        # the as-of tolerance keeps the name a member a few sessions after it leaves
        inside = [strategy.volumes[days[i]]["BBB"] for i in range(self.OUT[0] - 5, self.OUT[0])]
        self.assertEqual(inside, list(self.volumes["BBB"][self.OUT[0] - 5:self.OUT[0]]))
        for i in range(self.OUT[0] + 10, self.OUT[1]):
            self.assertEqual(strategy.volumes[days[i]]["BBB"], 0.0, (pit_exit, i))
        back = self.OUT[1] + 10
        self.assertEqual(strategy.volumes[days[back]]["BBB"], self.volumes["BBB"][back])

    def test_liquidate(self):
        self._check("liquidate", cut_rows=True)

    def test_hold(self):
        self._check("hold", cut_rows=False)


class ExecutionUnchangedTest(unittest.TestCase):
    """Same fills, same commissions, same NAV, with or without the volume column."""

    def _pair(self, volumes, **kwargs):
        closes = _closes()
        closes["BBB"][60:62] = np.nan
        bare = panel(closes)
        before = _run(bare, Rotate, **kwargs)
        after = _run(with_volume(bare, volumes), Rotate, **kwargs)
        return before, after

    def assertSameRun(self, before, after):
        self.assertGreater(len(before.fills), 10)
        self.assertEqual(before.fills, after.fills)
        self.assertEqual(before.navs, after.navs)  # bit for bit, hence to the cent
        self.assertEqual(before.broker.getvalue(), after.broker.getvalue())

    def test_real_volume(self):
        self.assertSameRun(*self._pair(_volumes()))

    def test_volume_far_below_the_order_size_caps_nothing(self):
        """Two shares a bar against orders of thousands: a volume cap would bind on every fill."""
        before, after = self._pair({"AAA": np.full(N, 2.0), "BBB": np.full(N, 2.0)})
        self.assertSameRun(before, after)
        self.assertFalse(any(f[0] == "PARTIAL" for f in after.fills))
        self.assertTrue(any(abs(f[2]) > 1_000 for f in after.fills))

    def test_zero_volume_fills_anyway(self):
        before, after = self._pair({"AAA": np.zeros(N), "BBB": np.zeros(N)})
        self.assertSameRun(before, after)

    def test_leading_bfill(self):
        self.assertSameRun(*self._pair(_volumes(), leading_fill="bfill"))


if __name__ == "__main__":
    unittest.main()


class UnroutedSymbolTest(unittest.TestCase):
    """A list whose names no dataset carries gives an empty panel, not ``KeyError: 'date'``."""

    def test_no_routed_symbol_gives_an_empty_panel(self):
        universe = pd.DataFrame({"symbol": ["AAA"], "repo_id": ["paperswithbacktest/Stocks-Daily-Price"]})
        get_pricing = getattr(pwb_ds.get_pricing, "__wrapped__", pwb_ds.get_pricing)
        with mock.patch.object(pwb_ds, "load_dataset", lambda *a, **k: universe.copy()), \
                mock.patch.object(pwb_ds, "_load_for_pricing", side_effect=AssertionError("nothing to load")), \
                mock.patch.object(pwb_ds, "_bare_symbol_routes", lambda u: {}), \
                mock.patch.object(pwb_ds, "_arbitrated_symbols", lambda u: set()), \
                mock.patch.object(pwb_ds, "_dated_names", lambda u: {}), \
                mock.patch("builtins.print"):
            for fields in (["close"], ["open", "close", "volume"]):
                out = get_pricing(["EQR"], fields=fields, start_date="2020-01-01", end_date="2020-12-31")
                self.assertTrue(out.empty)
                self.assertIsInstance(out.index, pd.DatetimeIndex)
                self.assertEqual(out.index.name, "date")
                self.assertIsInstance(out.columns, pd.MultiIndex)
                self.assertEqual(out.attrs["pwb_routes"], {})
