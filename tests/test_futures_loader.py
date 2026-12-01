"""load_futures / add_futures on a synthetic copy of the three Futures-Daily-Price tables."""
import warnings

import numpy as np
import pandas as pd
import pytest

from pwb.datasets import futures as fut


def _tables():
    days = pd.bdate_range("2020-01-01", "2020-01-31")
    rows = []
    for sym, ltd, base, vol in (("CLG20", "2020-01-21", 50.0, 1000), ("CLH20", "2020-02-20", 51.0, 10),
                                ("CLM20", "2020-05-19", 53.0, 1), ("GCG20", "2020-02-26", 1500.0, 100)):
        root = sym[:2]
        month = "FGHJKMNQUVXZ".index(sym[2]) + 1
        for i, d in enumerate(days):
            if d > pd.Timestamp(ltd):
                continue
            px = base + i
            rows.append(dict(date=d, root=root, symbol=sym, delivery_year=2020, delivery_month=month,
                             first_trade_date=pd.Timestamp("2019-01-02"), last_trade_date=pd.Timestamp(ltd),
                             multiplier=1000.0 if root == "CL" else 100.0, tick_size=0.01 if root == "CL" else 0.1,
                             exchange="NYMEX", venue="XNYM", currency="USD", open=px, high=px + 0.5, low=px - 0.5,
                             close=px, settlement=px, volume=vol + (5000 if sym == "CLH20" and i >= 10 else 0),
                             settlement_suspect=False))
    daily = pd.DataFrame(rows)
    daily.loc[(daily.symbol == "CLG20") & (daily.date == "2020-01-08"), ["settlement", "settlement_suspect"]] = (-37.63, True)
    contracts = daily.drop_duplicates("symbol")[["root", "symbol", "delivery_year", "delivery_month", "first_trade_date",
                                                  "last_trade_date", "multiplier", "tick_size", "exchange", "venue",
                                                  "currency"]].reset_index(drop=True)
    cont = daily[daily.root == "CL"].copy()
    cont = cont[(cont.symbol == "CLG20") & (cont.date < "2020-01-15") | (cont.symbol == "CLH20") & (cont.date >= "2020-01-15")]
    cont = cont.assign(rank=1, rolled=cont.date == pd.Timestamp("2020-01-15"))
    for p in ("ratio_adj", "diff_adj"):
        for c in ("open", "high", "low", "close"):
            cont[f"{p}_{c}"] = cont[c] + (100 if p == "ratio_adj" else 200)
    return {"daily": daily, "contracts": contracts, "continuous": cont}


@pytest.fixture
def tables(monkeypatch):
    t = _tables()
    calls = []

    def read(table, use_hf=False, start=None, end=None):
        calls.append((table, start, end))
        df = t[table].copy()
        if "date" in df and start is not None:
            df = df[df["date"] >= pd.Timestamp(start)]
        return df

    monkeypatch.setattr(fut, "_read_table", read)
    return calls


def test_daily_is_filtered_by_root(tables):
    df = fut.load_futures("CL", start="2020-01-10")
    assert set(df["root"]) == {"CL"} and df["date"].min() >= pd.Timestamp("2020-01-10")
    assert tables == [("daily", "2020-01-10", None)]
    assert df["symbol"].dtype == object


def test_contracts_and_an_unknown_root_warns(tables):
    with pytest.warns(UserWarning, match="ZZ"):
        df = fut.load_futures(["GC", "ZZ"], kind="contracts")
    assert list(df["symbol"]) == ["GCG20"]


def test_continuous_views(tables):
    full = fut.load_futures("CL", kind="continuous")
    assert "ratio_adj_close" in full and "diff_adj_close" in full
    ratio = fut.load_futures("CL", kind="continuous", rank=1, adjust="ratio")
    assert list(ratio.columns) == ["date", "root", "rank", "symbol", "last_trade_date", "rolled",
                                   "open", "high", "low", "close", "volume"]
    np.testing.assert_allclose(ratio["close"], full["ratio_adj_close"])
    raw = fut.load_futures("CL", kind="continuous", adjust="none").set_index("date")
    # the suspect settlement is replaced by the traded close
    assert raw.loc["2020-01-08", "close"] == full.set_index("date").loc["2020-01-08", "close"]
    with pytest.raises(ValueError, match="rank is 1 to 6"):
        fut.load_futures("CL", kind="continuous", rank=7)
    with pytest.raises(ValueError, match="kind='continuous' only"):
        fut.load_futures("CL", rank=1)


def test_engine_table_drops_suspect_settlements():
    t = fut.engine_table(_tables()["daily"])
    row = t[(t.symbol == "CLG20") & (t.date == "2020-01-08")].iloc[0]
    assert np.isnan(row["settlement"]) and row["close"] > 0


def test_chain_and_specs(tables):
    tw = pytest.importorskip("tradewind.futures")
    chain = fut.load_futures("CL", kind="chain")
    assert isinstance(chain, tw.FutureChain) and [c.symbol for c in chain] == ["CLG20", "CLH20", "CLM20"]
    assert chain.contract("CLG20").multiplier == 1000.0
    specs = fut.futures_specs(fut.load_futures(["CL", "GC"]), margins={"CL": 6000.0}, commission=2.5)
    assert specs["CL"].initial_margin == 6000.0 and specs["GC"].initial_margin == 0.0
    assert specs["GC"].multiplier == 100.0 and specs["CL"].commission == 2.5


def test_add_futures_trades_the_contracts_and_rolls_them(tables):
    tw = pytest.importorskip("tradewind")
    futures = pytest.importorskip("tradewind.futures")

    class Long(tw.Strategy):
        params = (("chain", None),)

        def __init__(self):
            self.roller = futures.Roller(self, self.p.chain, futures.RollOnVolume())

        def next(self):
            self.roller.target(1)

    engine = tw.Engine()
    chains = fut.add_futures(engine, "CL", margins={"CL": 5000.0}, commission=2.0)
    engine.addstrategy(Long, chain=chains["CL"])
    engine.broker.setcash(100_000.0)
    strat = engine.run()[0]
    rolls = strat.roller.rolls
    assert len(rolls) == 1 and (rolls[0].old, rolls[0].new) == ("CLG20", "CLH20")
    with pytest.raises(ValueError, match="name the roots"):
        fut.add_futures(engine, None)


def test_add_futures_keeps_the_ranks_it_is_asked_for(tables):
    pytest.importorskip("tradewind.futures")
    tw = pytest.importorskip("tradewind")
    # CLM20 is listed but never held by the rolled series: not a feed by default
    assert fut.contract_symbols("CL") == {"CLG20", "CLH20"}
    chains = fut.add_futures(tw.Engine(), "CL")
    assert [c.symbol for c in chains["CL"]] == ["CLG20", "CLH20"]
    every = fut.add_futures(tw.Engine(), "CL", ranks=None)
    assert [c.symbol for c in every["CL"]] == ["CLG20", "CLH20", "CLM20"]
    assert fut.contract_symbols("CL", ranks=[2]) == set()


def test_a_root_without_multiplier_has_no_chain_and_no_spec(tables, monkeypatch):
    pytest.importorskip("tradewind.futures")
    t = _tables()
    c = t["contracts"].copy()
    c.loc[c.root == "GC", "multiplier"] = np.nan
    with pytest.warns(UserWarning, match="no known multiplier"):
        chains = fut.chains_from_contracts(c)
    assert set(chains) == {"CL"}
    with pytest.raises(ValueError, match="no multiplier"):
        fut.futures_specs(c[c.root == "GC"])


def test_private_vx_reads_named_tables_and_retains_availability(monkeypatch):
    from pwb import datasets

    snapshot = _tables()
    for table, rows in snapshot.items():
        rows = rows.loc[rows["root"].eq("CL")].copy()
        rows["root"] = "VX"
        rows["symbol"] = rows["symbol"].str.replace("CL", "VX", regex=False)
        if "date" in rows:
            rows["known_at"] = rows["date"].dt.tz_localize("UTC") + pd.Timedelta(hours=23)
        snapshot[table] = rows.drop(columns=["multiplier", "tick_size", "currency", "settlement_suspect"], errors="ignore")
    requests = []

    def read(name, split, **kwargs):
        requests.append((name, split, kwargs["use_hf"]))
        return snapshot[split].copy()

    monkeypatch.setattr(datasets, "load_dataset", read)
    repo = "paperswithbacktest/Futures-Daily-VX"
    daily = fut.load_futures("VX", dataset=repo)
    assert daily["multiplier"].eq(1000).all() and daily["tick_size"].eq(0.05).all()
    assert daily["currency"].eq("USD").all()
    raw = fut.load_futures("VX", kind="continuous", rank=1, adjust="none", dataset=repo)
    assert "known_at" in raw and raw["close"].notna().all()
    assert fut.contract_symbols("VX", ranks=[1], dataset=repo) == {"VXG20", "VXH20"}
    assert requests == [(repo, "daily", True), (repo, "continuous", True), (repo, "continuous", True)]


def test_standard_loader_accepts_the_qualified_name_and_named_split(monkeypatch):
    from pwb import datasets

    monkeypatch.setenv("HF_ACCESS_TOKEN", "test-token")
    seen = []

    def read(name, split, **kwargs):
        seen.append((name, split))
        return pd.DataFrame({"symbol": ["VXG20"], "date": ["2020-01-02"]})

    monkeypatch.setattr(datasets, "_load_dataset_from_hf", read)
    rows = datasets.load_dataset("paperswithbacktest/Futures-Daily-VX", split="daily", use_hf=True)
    assert rows["symbol"].tolist() == ["VXG20"]
    assert seen == [("Futures-Daily-VX", "daily")]


def test_constant_maturity_uses_observed_brackets_and_price_weights():
    snapshot = pd.DataFrame({
        "date": ["2024-01-03"] * 3,
        "last_trade_date": ["2024-01-23", "2024-02-02", "2024-02-12"],
        "symbol": ["VXG24", "VXF24-late", "VXH24"],
        "settlement": [10.0, 100.0, 20.0], "close": [10.0, 100.0, 20.0],
        "known_at": ["2024-01-03 23:00Z", "2024-01-04 23:00Z", "2024-01-03 23:00Z"],
    })
    result = fut.constant_maturity_weights(snapshot, 30)
    assert result["symbol"].tolist() == ["VXG24", "VXH24"]
    np.testing.assert_allclose(result["weight"], [1 / 3, 2 / 3])
    assert fut.constant_maturity_weights(snapshot, 150).empty
