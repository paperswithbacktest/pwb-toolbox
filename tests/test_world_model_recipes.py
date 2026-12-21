"""Recipe integration tests using source-shaped local Parquet shards."""

from datetime import date
import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import scipy.sparse as sp

from pwb.world_model import WorldModel, WorldModelNotAvailable, WorldModelUnpublished, _nav_recipe, _text_recipes
from pwb.world_model._recipes import EVENT_RECIPE_METHOD

from test_world_model import EDGES_SCHEMA, ENTITIES_SCHEMA, IDENTIFIERS_SCHEMA, edge, entity, ident, write_table


def write_input(path, name, rows):
    directory = path / name
    directory.mkdir(exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), directory / "train-00000-of-00001.parquet")
    return directory


def test_text_peers_uses_filing_times_and_the_papers_feature_space(tmp_path):
    identities = [ident(f"E{i}", str(i).zfill(10), "2017-01-01", None, "2017-01-01", scheme="cik")
                  for i in range(1, 104)]
    write_table(tmp_path / "WorldModel-Identifiers", identities, IDENTIFIERS_SCHEMA)
    companies = {row["entity_id"] for row in identities}
    write_table(tmp_path / "WorldModel-Entities", [entity(i, i, "2017-01-01", None, "2017-01-01")
                                                  for i in sorted(companies)], ENTITIES_SCHEMA)

    def filing(i, day, terms, acceptance=None):
        return dict(cik=str(i).zfill(10), symbol=f"S{i}", date=date.fromisoformat(day),
                    section="business", text=terms,
                    filing_url=f"https://www.sec.gov/{i:010d}-{day[2:4]}-000001",
                    acceptance_datetime=acceptance)

    rows = [filing(1, "2019-04-04", "turbine rotor blade")]
    rows.extend(filing(i, "2019-04-04", "restaurant menu lunch") for i in range(2, 102))
    rows.extend([filing(102, "2020-03-10", "turbine rotor blade", "2020-03-10T14:00:00Z"),
                 filing(103, "2020-03-10", "turbine rotor blade", "2020-03-10T18:00:00Z")])
    write_input(tmp_path, "Stocks-Yearly-Sections10K", rows)

    wm = WorldModel(local_dir=tmp_path)
    assert wm.get_graph("2020-03-10T13:59:59Z", "text_similar", recipes=True).empty
    result = wm.get_graph("2020-03-10T14:00:00Z", "text_similar", recipes=True)
    assert result[["src", "dst"]].values.tolist() == [["E1", "E102"]]
    assert result["weight"].iloc[0] == pytest.approx(1.0, abs=1e-6)
    assert result["known_at"].iloc[0] == pd.Timestamp("2020-03-10T14:00:00Z")
    assert result["source_doc"].iloc[0] == "0000000102-20-000001"


def test_text_peers_read_sections_whose_symbol_is_null(tmp_path):
    # Stocks-Yearly-Sections10K rebuilt from EDGAR has no ``symbol`` before 2006 and no
    # ``acceptance_datetime`` column: filings are matched by ``cik`` alone.
    identities = [ident(f"E{i}", str(i).zfill(10), "2001-01-01", None, "2001-01-01", scheme="cik")
                  for i in range(1, 104)]
    write_table(tmp_path / "WorldModel-Identifiers", identities, IDENTIFIERS_SCHEMA)
    companies = {row["entity_id"] for row in identities}
    write_table(tmp_path / "WorldModel-Entities", [entity(i, i, "2001-01-01", None, "2001-01-01")
                                                  for i in sorted(companies)], ENTITIES_SCHEMA)

    def filing(i, day, terms):
        return dict(cik=str(i).zfill(10), symbol=None, date=date.fromisoformat(day),
                    section="business", text=terms,
                    filing_url=f"https://www.sec.gov/{i:010d}-{day[2:4]}-000001")

    rows = [filing(1, "2003-04-04", "turbine rotor blade")]
    rows.extend(filing(i, "2003-04-04", "restaurant menu lunch") for i in range(2, 102))
    rows.append(filing(102, "2004-03-10", "turbine rotor blade"))
    write_input(tmp_path, "Stocks-Yearly-Sections10K", rows)

    result = WorldModel(local_dir=tmp_path).get_graph("2004-03-12T00:00:00Z", "text_similar", recipes=True)
    assert result[["src", "dst"]].values.tolist() == [["E1", "E102"]]


def test_text_recipe_primitives_match_published_lazy_prices_cosine():
    # Expected from published/lazy_prices/strategy.py at fb2548530965, with
    # matched business and risk-factor sections summed before normalization.
    def year(rows, day):
        return pd.DataFrame([
            dict(cik="1", symbol="AAA", section=section, date=day, text=text,
                 filing_url=f"https://www.sec.gov/0000000001-{day[2:4]}-000001")
            for section, text in rows
        ])

    _, previous = _text_recipes.year_features(year([
        ("business", "the rotor rotor drives wing"), ("risk_factors", "weather flood"),
    ], "2019-03-10"))
    _, current = _text_recipes.year_features(year([
        ("business", "rotor drives propulsion"), ("risk_factors", "weather litigation"),
    ], "2020-03-10"))
    idf = _text_recipes.idf(previous)
    aggregate = sp.csr_matrix([[1, 1]], dtype=np.float32)
    old_vector = _text_recipes.weigh((aggregate @ previous).tocsr(), idf)
    new_vector = _text_recipes.weigh((aggregate @ current).tocsr(), idf)
    assert new_vector.multiply(old_vector).sum() == pytest.approx(0.516031027, abs=1e-6)


def test_text_peers_match_the_pinned_industry_momentum_paper():
    # Directed output of papers@fb2548530965102def654a45355351bdd9bd5f3e,
    # published/text_based_industry_momentum/strategy.py::text_peers.
    def filing(cik, day, terms):
        return dict(cik=str(cik), symbol=f"S{cik}", date=day, section="business", text=terms,
                    filing_url=f"https://www.sec.gov/{cik:010d}-{day[2:4]}-000001")

    previous = [filing(1, "2019-04-04", "turbine rotor blade")]
    previous.extend(filing(i, "2019-04-04", "restaurant menu lunch") for i in range(2, 102))
    current = [filing(102, "2020-03-10", "turbine rotor blade"), filing(103, "2020-03-11", "rotor blade")]
    features = {year: _text_recipes.year_features(pd.DataFrame(rows))
                for year, rows in ((2019, previous), (2020, current))}
    result = _text_recipes.text_peers(lambda year: features.get(year, (None, None)), [2019, 2020])
    keys = sorted((int(row.cik), row.date.strftime("%Y-%m-%d"), int(row.cik_peer))
                  for row in result.itertuples())
    assert keys == [(102, "2020-03-10", 1), (103, "2020-03-11", 1), (103, "2020-03-11", 102)]


def test_events_exclude_earlier_snapshots_of_unannounced_earnings(tmp_path):
    identities = [
        ident("ISSUER", "0000000010", "2017-01-01", None, "2017-01-01", scheme="cik"),
        ident("ISSUER", "AAA", "2017-01-01", None, "2017-01-01"),
    ]
    write_table(tmp_path / "WorldModel-Identifiers", identities, IDENTIFIERS_SCHEMA)
    companies = {row["entity_id"] for row in identities}
    write_table(tmp_path / "WorldModel-Entities", [entity(i, i, "2017-01-01", None, "2017-01-01")
                                                  for i in sorted(companies)], ENTITIES_SCHEMA)
    filing = dict(symbol="AAA", cik="0000000010", date=date(2020, 3, 10),
                  accession_number="0000000010-20-000001")
    write_input(tmp_path, "Stocks-Daily-Disclosures8K", [dict(filing, primary_category="operations")])
    write_input(tmp_path, "Stocks-Daily-Text8K", [filing])
    write_input(tmp_path, "Stocks-Weekly-EarningSurprise", [
        dict(symbol="AAA", datetime=pd.Timestamp("2020-03-09"), date_pub=date(2020, 3, 13), eps_surprise=0.15),
    ])

    wm = WorldModel(local_dir=tmp_path)
    assert wm.get_graph("2020-03-10T20:00:00Z", "concerns", recipes=True, period="latest_known").empty
    result = wm.get_graph("2020-03-12", "concerns", recipes=True, period="latest_known")
    assert result["source_doc"].tolist() == ["0000000010-20-000001"]
    assert result["known_at"].iloc[0] == pd.Timestamp("2020-03-11T03:59:59Z")
    result = wm.get_graph("2020-03-13", "concerns", recipes=True, period="latest_known")
    assert set(result["source_doc"]) == {"0000000010-20-000001", "AAA:2020-03-13"}
    assert set(result["dst"]) == {"ISSUER"}

    write_table(tmp_path / "WorldModel-Edges-Events", [
        edge("ARCHIVED", "ISSUER", "concerns", "2020-03-10", "2020-03-11", "2020-03-10", method="events:v1"),
    ], EDGES_SCHEMA)
    archived = wm.get_graph("2020-03-13", "concerns", period="latest_known")
    assert archived["src"].tolist() == ["ARCHIVED"]
    selected = wm.get_graph("2020-03-13", "concerns", recipes=True, period="latest_known",
                            method="events:v2:filings-and-earnings-surprises")
    assert set(selected["source_doc"]) == {"0000000010-20-000001", "AAA:2020-03-13"}


@pytest.mark.parametrize("with_archive", [False, True])
def test_explicit_events_reports_the_missing_source(tmp_path, with_archive):
    filing = dict(symbol="AAA", cik="0000000010", date=date(2020, 3, 10),
                  accession_number="0000000010-20-000001")
    write_input(tmp_path, "Stocks-Daily-Disclosures8K", [dict(filing, primary_category="operations")])
    write_input(tmp_path, "Stocks-Daily-Text8K", [filing])
    if with_archive:
        write_table(tmp_path / "WorldModel-Edges-Events", [
            edge("OLD", "ISSUER", "concerns", "2020-03-10", "2020-03-11", "2020-03-10", method="events:v1"),
        ], EDGES_SCHEMA)

    wm = WorldModel(local_dir=tmp_path)
    with pytest.raises(WorldModelUnpublished, match="Stocks-Weekly-EarningSurprise"):
        wm.get_graph("2020-03-13", "concerns", recipes=True, method=EVENT_RECIPE_METHOD, period="latest_known")
    if not with_archive:
        with pytest.raises(WorldModelUnpublished, match="Stocks-Weekly-EarningSurprise"):
            wm.get_graph("2020-03-13", "concerns", recipes=True, period="latest_known")


def test_events_wait_for_first_entity_registration(tmp_path):
    write_table(tmp_path / "WorldModel-Identifiers", [
        ident("ISSUER", "0000000010", "2017-01-01", None, "2017-01-01", scheme="cik"),
    ], IDENTIFIERS_SCHEMA)
    write_table(tmp_path / "WorldModel-Entities", [
        entity("ISSUER", "Old registration", "2017-01-01", None, "2020-03-12"),
        entity("ISSUER", "New registration", "2017-01-01", None, "2020-03-13", vintage="v2"),
    ], ENTITIES_SCHEMA)
    filing = dict(symbol="AAA", cik="0000000010", date=date(2020, 3, 10),
                  accession_number="0000000010-20-000001")
    write_input(tmp_path, "Stocks-Daily-Disclosures8K", [dict(filing, primary_category="operations")])
    write_input(tmp_path, "Stocks-Daily-Text8K", [filing])
    write_input(tmp_path, "Stocks-Weekly-EarningSurprise", [
        dict(symbol="BBB", datetime=pd.Timestamp("2020-03-25"), date_pub=date(2020, 3, 25), eps_surprise=0.15),
    ])

    wm = WorldModel(local_dir=tmp_path)
    assert wm.get_graph("2020-03-12T11:59:59Z", "concerns", recipes=True, period="latest_known").empty
    result = wm.get_graph("2020-03-14", "concerns", recipes=True, period="latest_known")
    assert result["dst"].tolist() == ["ISSUER"]
    assert result["known_at"].tolist() == [pd.Timestamp("2020-03-12T12:00:00Z")]


def test_nav_uses_tagged_snapshot_and_returns_window_correlations(tmp_path):
    rng = np.random.default_rng(42)
    rows = []
    dates = pd.date_range("2014-12-31", "2020-12-31", freq="ME")
    shared, idiosyncratic = rng.normal(0, 0.02, (2, len(dates)))
    for slug, returns in {"one": shared + idiosyncratic, "two": shared - idiosyncratic,
                          "three": shared, "four": shared + rng.normal(0, 0.01, len(dates))}.items():
        rows.extend({"slug": slug, "date": day.date(), "value": nav}
                    for day, nav in zip(dates, np.cumprod(1 + returns)))
    # This series would meet the minimum history only by counting a bar
    # after the NAV tag. It must remain absent even after publication.
    partial = pd.date_range("2018-01-31", "2020-12-31", freq="ME").append(pd.DatetimeIndex(["2021-01-02"]))
    values = np.cumprod(1 + rng.normal(0, 0.02, len(partial)))
    rows.extend({"slug": "short", "date": day.date(), "value": nav} for day, nav in zip(partial, values))
    directory = write_input(tmp_path, "Strategies-NAV", rows)
    (directory / "publication.json").write_text(json.dumps({
        "tag": "2020-12-31", "published_at": "2021-01-05T16:30:00Z",
    }))
    write_table(tmp_path / "WorldModel-Edges-Strategy", [
        edge("A", "B", "shares_signal", "2020-12-01", None, "2020-12-01"),
        edge("C", "D", "nav_corr", "2020-12-01", None, "2021-01-06"),
    ], EDGES_SCHEMA)

    wm = WorldModel(local_dir=tmp_path)
    before = wm.get_graph("2021-01-05T16:29:59Z", "nav_corr", recipes=True, period="latest_known")
    assert before.empty
    result = wm.get_graph("2021-01-05T16:30:00Z", "nav_corr", recipes=True, period="latest_known")
    assert not result.empty
    assert set(result["known_at"]) == {pd.Timestamp("2021-01-05T16:30:00Z")}
    assert result["source_doc"].str.endswith("@2020-12-31").all()
    assert result["weight"].between(-1, 1).all()
    assert (result["weight"] < -0.5).any()
    stored = wm.get_graph("2021-01-06", "nav_corr", period="latest_known")
    assert stored[["src", "dst"]].values.tolist() == [["C", "D"]]
    short = _nav_recipe._strategy_entity("short", "2020-12-31")
    assert short not in set(result["src"]) | set(result["dst"])

    frame = pd.DataFrame(rows)
    early_publication = pd.Timestamp("2020-12-31T15:00:00Z")
    boundary = pd.Timestamp("2021-01-01T04:59:59Z")
    preceding = _nav_recipe.recipe([frame], "2020-12-31", early_publication, boundary)
    assert pd.to_datetime(preceding["valid_to"]).lt(pd.Timestamp("2021-01-01")).all()
    closed = _nav_recipe.recipe([frame], "2020-12-31", early_publication, boundary + pd.Timedelta(seconds=1))
    latest = closed[pd.to_datetime(closed["valid_to"]).eq(pd.Timestamp("2021-01-01"))]
    assert not latest.empty
    assert set(latest["known_at"]) == {boundary}

    # A bare date maps to the end of day D. Neither that reader nor the
    # Parquet projection may use D's closing NAV in the signal for D.
    (directory / "publication.json").write_text(json.dumps({
        "tag": "2020-12-31", "published_at": early_publication.isoformat(),
    }))
    opts = dict(relations="nav_corr", recipes=True, period="latest_known")
    on_d = wm.get_graph("2020-12-31", **opts)
    assert not on_d.empty
    assert pd.to_datetime(on_d["valid_to"]).lt(pd.Timestamp("2021-01-01")).all()
    modified = [{**row, "value": row["value"] * 10} if row["date"] == date(2020, 12, 31) else row for row in rows]
    write_input(tmp_path, "Strategies-NAV", modified)
    pd.testing.assert_frame_equal(wm.get_graph("2020-12-31", **opts), on_d)
    following = wm.get_graph("2021-01-01", **opts)
    assert pd.to_datetime(following["valid_to"]).eq(pd.Timestamp("2021-01-01")).any()


def test_unreadable_recipe_inputs_do_not_fall_through_to_an_empty_graph(tmp_path):
    directory = tmp_path / "Stocks-Yearly-Sections10K"
    directory.mkdir()
    (directory / "manifest.json").write_text("{ broken")
    write_table(tmp_path / "WorldModel-Edges-InputOutput", [
        edge("A", "B", "io_flow", "2020-01-01", "2021-01-01", "2020-01-01"),
    ], EDGES_SCHEMA)

    wm = WorldModel(local_dir=tmp_path)
    with pytest.raises(WorldModelNotAvailable, match="Stocks-Yearly-Sections10K.*unreadable"):
        wm.get_graph("2020-03-10", "text_similar", recipes=True)
