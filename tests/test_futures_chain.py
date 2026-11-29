"""load_futures_chain / load_futures_contracts / the cost model, on synthetic tables."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("tradewind.futures")

from pwb_toolbox.datasets import futures_chain as fc  # noqa: E402

DAYS = pd.bdate_range("2021-12-01", "2022-02-28")
# CL rolls through every month: G22, H22, J22, K22 are its cycle
CONTRACTS = (("CLG22", "2022-01-20", "2021-01-04", 1),
             ("CLH22", "2022-02-18", "2021-02-01", 2),
             ("CLJ22", "2022-03-22", "2021-03-01", 3),
             ("CLK22", "2022-04-20", "2022-01-10", 4))  # listed in the window


def _volume(sym, i):
    # CLH22 overtakes CLG22 on the 20th session (2021-12-28), CLJ22 overtakes CLH22 on the 45th
    return {"CLG22": 1000 if i < 19 else 100, "CLH22": 500 if i < 19 else (2000 if i < 44 else 300),
            "CLJ22": 50 if i < 44 else 3000, "CLK22": 10}[sym]


def _tables():
    rows = []
    for sym, ltd, ftd, n in CONTRACTS:
        for i, d in enumerate(DAYS):
            if d > pd.Timestamp(ltd) or d < pd.Timestamp(ftd):
                continue
            px = 70.0 + n + 0.1 * i
            rows.append(dict(date=d, root="CL", symbol=sym, first_trade_date=pd.Timestamp(ftd),
                             last_trade_date=pd.Timestamp(ltd), multiplier=1000.0, tick_size=0.01,
                             currency="USD", open=px, high=px + 0.2, low=px - 0.2, close=px, settlement=px,
                             volume=_volume(sym, i), settlement_suspect=False))
    daily = pd.DataFrame(rows)
    contracts = daily.drop_duplicates("symbol")[["root", "symbol", "first_trade_date", "last_trade_date",
                                                  "multiplier", "tick_size", "currency"]].copy()
    contracts["last_session"] = contracts["last_trade_date"]
    contracts["n_sessions"] = 10
    contracts["total_volume"] = 1
    contracts = pd.concat([contracts, pd.DataFrame([dict(root="ES", symbol="ESH22", first_trade_date=pd.Timestamp("2020-12-01"),
                                                          last_trade_date=pd.Timestamp("2022-03-18"), multiplier=50.0)])])
    return {"daily": daily, "contracts": contracts.reset_index(drop=True)}


def _costs():
    rank = pd.DataFrame([
        # 2021 figures, published on 2021-12-31: usable from that day on
        dict(symbol="CL", year=2021, rank=1, spread_bps=2.0, available_from="2021-12-31"),
        dict(symbol="CL", year=2021, rank=2, spread_bps=4.0, available_from="2021-12-31"),
        # 2022 figures, only from 2022-12-31: never inside this window
        dict(symbol="CL", year=2022, rank=1, spread_bps=99.0, available_from="2022-12-31"),
        dict(symbol="CL", year=2022, rank=2, spread_bps=99.0, available_from="2022-12-31"),
    ])
    front = pd.DataFrame([dict(symbol="CL", year=2020, spread_bps=6.0, available_from="2021-01-01")])
    contract = pd.DataFrame([dict(symbol="CLH22", root="CL", year=2021, spread_bps=10.0, available_from="2022-01-03")])
    return {"rank": rank, "front": front, "contract": contract}


@pytest.fixture
def data(monkeypatch):
    t, c = _tables(), _costs()
    monkeypatch.setattr(fc, "_read", lambda dataset, table, start=None, end=None, use_hf=False: t[table].copy())
    monkeypatch.setattr(fc, "_read_costs", lambda basis, use_hf=False: c[basis].copy())
    return t


# -- contracts --------------------------------------------------------------------------------------


def test_contracts_are_point_in_time(data):
    listed = fc.load_futures_contracts("CL", as_of="2022-01-07")
    assert list(listed["symbol"]) == ["CLG22", "CLH22", "CLJ22"]          # CLK22 listed on the 10th
    assert not set(fc.REALISED_COLUMNS) & set(listed.columns)
    later = fc.load_futures_contracts("CL", start="2022-02-01", as_of="2022-01-10", realised=True)
    assert list(later["symbol"]) == ["CLH22", "CLJ22", "CLK22"]           # CLG22 expired before start
    assert "last_session" in later.columns


def test_contracts_unknown_root_warns(data):
    with pytest.warns(UserWarning, match="ZZ"):
        listed = fc.load_futures_contracts(["ES", "ZZ"])
    assert list(listed["symbol"]) == ["ESH22"]


# -- costs ------------------------------------------------------------------------------------------


def test_no_cost_used_before_available_from():
    table = _costs()["rank"].assign(available_from=lambda d: pd.to_datetime(d["available_from"]))
    rows = pd.DataFrame({"symbol": ["CL"] * 4, "rank": [1] * 4,
                         "date": pd.to_datetime(["2021-12-30", "2021-12-31", "2022-12-30", "2022-12-31"])})
    got = fc.costs_as_of(table, rows, ["symbol", "rank"])
    assert np.isnan(got.loc[0, "spread_bps"])                                # 2021 not over yet
    assert got.loc[1, "spread_bps"] == 2.0 and got.loc[1, "cost_year"] == 2021
    assert got.loc[2, "spread_bps"] == 2.0                                   # 2022 row not yet available
    assert got.loc[3, "spread_bps"] == 99.0 and got.loc[3, "cost_year"] == 2022


def test_chain_costs_point_in_time(data):
    chain = fc.load_futures_chain("CL", "2021-12-01", "2022-02-28", ranks=(1, 2), costs="rank")
    early = chain[chain["date"] < "2021-12-31"]
    # nothing in the rank table before 2021-12-31: the front-month 2020 row (available 2021) is used
    assert (early["cost_basis"] == "front").all() and (early["half_spread_bps"] == 3.0).all()
    late = chain[chain["date"] >= "2021-12-31"]
    measured = late["maturity_rank"] <= 2
    assert (late.loc[measured, "cost_basis"] == "rank").all()
    np.testing.assert_allclose(late.loc[measured, "half_spread_bps"], late.loc[measured, "maturity_rank"] * 1.0)
    # maturity rank 3 (CLG22 still printing) has no row: front month
    assert (late.loc[~measured, "cost_basis"] == "front").all()
    assert not (late["half_spread_bps"] == 49.5).any()                       # 2022 figures never used
    one = late.iloc[0]
    assert one["cost_per_contract"] == pytest.approx(one["half_spread_bps"] * 1e-4 * one["price"] * 1000.0)


def test_contract_basis_falls_back(data):
    chain = fc.load_futures_chain("CL", "2021-12-01", "2022-02-28", ranks=(1,), costs="contract")
    h = chain[(chain["symbol"] == "CLH22")]
    assert (h.loc[h["date"] >= "2022-01-03", "cost_basis"] == "contract").all()
    assert (h.loc[h["date"] >= "2022-01-03", "half_spread_bps"] == 5.0).all()
    g = chain[chain["symbol"] == "CLG22"]
    assert set(g["cost_basis"]) <= {"rank", "front"}


# -- chains -----------------------------------------------------------------------------------------


def test_roll_on_volume_decided_at_previous_close(data):
    chain = fc.load_futures_chain("CL", "2021-12-01", "2022-02-28", ranks=(1,), costs=None)
    front = chain.set_index("date")["symbol"]
    cross = DAYS[19]                                  # CLH22 out-trades CLG22 at this close
    assert front[DAYS[18]] == "CLG22" and front[cross] == "CLG22"
    assert front[DAYS[20]] == "CLH22"                 # held from the next session
    assert chain.set_index("date").loc[DAYS[20], "rolled"]
    second = DAYS[44]
    assert front[second] == "CLH22" and front[DAYS[45]] == "CLJ22"


def test_rank_two_is_the_next_listed_contract(data):
    t = data["contracts"].query("root == 'CL'").sort_values("last_trade_date")
    chain = fc.load_futures_chain("CL", "2021-12-01", "2022-02-28", ranks=(1, 2), costs=None)
    wide = chain.pivot(index="date", columns="rank", values="symbol").dropna()
    assert len(wide) > 40
    order = list(t["symbol"])
    ftd = t.set_index("symbol")["first_trade_date"]
    for d, row in wide.iterrows():
        i = order.index(row[1])
        assert row[2] == order[i + 1], d               # the next contract of the cycle, same bar
        assert ftd[row[2]] < d                          # already listed when chosen
    # both ranks roll on the same bar
    rolled = chain.pivot(index="date", columns="rank", values="rolled").dropna()
    assert (rolled[1] == rolled[2]).all()
    assert chain["last_trade_date"].notna().all()
    assert (chain["date"] <= chain["last_trade_date"]).all()


def test_roll_on_date_and_adjustment(data):
    raw = fc.load_futures_chain("CL", ranks=(1,), roll_rule="date", costs=None)
    # RollOnDate: decided at the close of the 13th (7 days before 2022-01-20), held from the 14th
    assert raw.loc[raw["date"] == "2022-01-13", "symbol"].iloc[0] == "CLG22"
    assert raw.loc[raw["date"] == "2022-01-14", "symbol"].iloc[0] == "CLH22"
    adj = fc.load_futures_chain("CL", ranks=(1,), roll_rule="date", adjustment="difference", costs=None)
    np.testing.assert_allclose(adj["close"] - adj["adjustment"], raw["close"])
    np.testing.assert_allclose(adj["price"], raw["close"])          # price stays raw


def test_bad_arguments(data):
    with pytest.raises(ValueError):
        fc.load_futures_chain("CL", ranks=(0,))
    with pytest.raises(ValueError):
        fc.load_futures_chain("CL", adjustment="back")
    with pytest.raises(ValueError):
        fc.load_futures_chain("CL", roll_rule="oi")
    with pytest.raises(ValueError):
        fc.load_futures_chain(None)


def test_maturity_rank_counts_every_month():
    d = pd.DataFrame({"root": ["GC"] * 3, "date": pd.to_datetime(["2022-01-03"] * 3),
                      "last_trade_date": pd.to_datetime(["2022-03-29", "2022-01-27", "2022-02-24"])})
    assert list(fc.maturity_rank(d)) == [3, 1, 2]
