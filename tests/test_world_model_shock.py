import pandas as pd
import pyarrow as pa
import pytest

from pwb_toolbox.world_model.propagate import (
    Shock,
    build_shock_list,
    method_id,
    score_shock,
)


def edge(src, dst, relation, *, weight=0.2, known_at="2024-04-05T14:00Z",
         valid_from="2023-01-01", valid_to="2024-01-01"):
    return {
        "src": src, "dst": dst, "relation": relation, "weight": weight,
        "known_at": pd.Timestamp(known_at), "valid_from": valid_from, "valid_to": valid_to,
        "confidence": 1.0, "source_doc": f"proof-{src}-{dst}", "method": "synthetic",
    }


def run(shock, rows, universe):
    return score_shock(shock, pd.DataFrame(rows), universe, draws=12).set_index(["entity_id", "channel"])


def test_as_of_new_york_before_shock_unknown_never_ranked():
    shock = Shock("country", "country", "demand_loss", "2024-11-03", "2024-11-04")
    rows = [
        edge("covered", "country", "geo_exposure", known_at="2024-11-04T04:59:59Z"),
        edge("missing", "country", "geo_exposure", known_at="2024-11-04T05:00:00Z"),
        edge("elsewhere", "other", "geo_exposure"),
        edge("expired", "country", "geo_exposure", valid_from="2021-01-01", valid_to="2022-01-01"),
    ]
    out = run(shock, rows, ["covered", "missing", "elsewhere", "expired"])
    assert out.loc[("covered", "combined"), "state"] == "exposed"
    assert out.loc[("elsewhere", "combined"), "state"] == "not_exposed"
    assert out.loc[("elsewhere", "geo"), "channel_rank"] < out.loc[("covered", "geo"), "channel_rank"]
    for company in ["missing", "expired"]:
        assert out.loc[(company, "combined"), "state"] == "unknown"
        assert pd.isna(out.loc[(company, "combined"), "score"])
    assert out.n_scored.eq(2).all()
    assert out.n_unknown.eq(2).all()
    with pytest.raises(ValueError, match="before the shock"):
        run(Shock("country", "country", "demand_loss", "2024-11-04", "2024-11-04"), rows, ["covered"])


def test_demand_supply_and_chain_follow_opposite_directions():
    edges = [
        edge("node", "vendor", "customer_of", weight=None),
        edge("vendor", "upstream", "customer_of", weight=0.25),
        edge("buyer", "node", "customer_of", weight=0.8),
        edge("buyer2", "buyer", "customer_of", weight=0.9),
        edge("upstream", "third", "customer_of", weight=0.25),
    ]
    universe = ["node", "vendor", "upstream", "buyer", "buyer2", "third"]
    demand = run(Shock("node", "company", "demand_loss", "2024-05-01", "2024-05-02"), edges, universe)
    assert demand.loc[("vendor", "supplier"), "raw_score"] == 0.10
    assert demand.loc[("vendor", "supplier"), "weight_imputed"]
    assert demand.loc[("upstream", "chain"), "raw_score"] == pytest.approx(0.25 * 0.10 * 0.5 * 0.60)
    assert demand.loc[("upstream", "chain"), "path"] == "upstream>vendor>node"
    assert ("third", "chain") not in demand.index
    assert ("buyer2", "chain") not in demand.index
    supply = run(Shock("node", "company", "supply_disruption", "2024-05-01", "2024-05-02"), edges, universe)
    assert supply.loc[("buyer", "customer"), "raw_score"] == 0.05
    assert supply.loc[("buyer2", "chain"), "path"] == "buyer2>buyer>node"
    assert ("upstream", "chain") not in supply.index


def test_second_order_path_does_not_reclassify_unknown():
    shock = Shock("country", "country", "demand_loss", "2024-05-01", "2024-05-02")
    rows = [
        edge("customer", "country", "geo_exposure"),
        edge("customer", "supplier", "customer_of"),
    ]
    out = run(shock, rows, ["customer", "supplier"])
    assert out.loc[("supplier", "combined"), "state"] == "unknown"
    assert out.loc[("supplier", "chain"), "raw_score"] > 0
    assert pd.isna(out.loc[("supplier", "chain"), "channel_rank"])
    assert pd.isna(out.loc[("supplier", "combined"), "rank_p10"])


def test_cost_producer_sign_and_sector_half_open_interval():
    shock = Shock("sector", "sector", "cost_shock", "2024-05-01", "2024-05-02")
    rows = [
        edge("producer", "sector", "in_sector", valid_to=None),
        edge("exited", "sector", "in_sector", valid_to="2024-05-01"),
    ]
    result = run(shock, rows, ["producer", "exited"])
    assert result.loc[("producer", "sector"), "sign"] == 1
    assert result.loc[("exited", "combined"), "state"] == "unknown"


def test_comovement_remains_separate_for_unknown_company():
    shock = Shock("node", "company", "financial", "2024-05-01", "2024-05-02")
    rows = [
        edge("node", "peer", "customer_of"),
        edge("other", "peer", "common_owner", weight=0.02),
        edge("other", "unexposed", "common_owner", weight=0.06),
    ]
    out = run(shock, rows, ["peer", "other", "unexposed"])
    first = out.loc[("other", "comovement")]
    assert first.raw_score == pytest.approx(0.05 * 0.5 * 0.60)
    assert first.path == "other>peer>node"
    assert first.path_relations == "common_owner>customer_of"
    assert pd.isna(first.channel_rank)
    assert out.loc[("other", "combined"), "state"] == "unknown"


def test_sector_io_uses_dated_vintage_and_gross_output():
    release = "2024-03-01T14:00Z"
    rows = [
        edge("company", "upstream", "in_sector", valid_to=None),
        edge("producer", "downstream", "in_sector", valid_to=None),
        edge("upstream", "downstream", "io_flow", weight=0.2, known_at=release),
        edge("upstream", "downstream", "io_flow", weight=0.8, known_at="2024-05-02T14:00Z"),
    ]
    outputs = pd.DataFrame([
        {"entity_id": sector, "period": "2023-01-01", "known_at": release,
         "source_doc": "historical-table", "gross_output": gross}
        for sector, gross in [("upstream", 100), ("downstream", 200)]
    ])
    shock = Shock("downstream", "sector", "demand_loss", "2024-05-01", "2024-05-02")
    out = score_shock(shock, pd.DataFrame(rows), ["company", "producer"],
                      gross_output=outputs, draws=12).set_index(["entity_id", "channel"])
    io = out.loc[("company", "io")]
    assert io.raw_score == pytest.approx(0.2 * 2 * 0.5 * 0.60)
    assert io.evidence_known_at < pd.Timestamp("2024-05-02T04:00Z")
    assert "historical-table" in io.evidence
    assert out.loc[("producer", "combined"), "state"] == "exposed"
    assert ("company", "io") not in run(shock, rows, ["company", "producer"]).index


def test_geography_fallback_prefers_direct_and_uses_only_dated_gdp():
    shock = Shock("country", "country", "demand_loss", "2024-05-01", "2024-05-02")
    rows = [
        edge("direct", "country", "geo_exposure", weight=0.04),
        edge("direct", "region", "geo_exposure", weight=0.6),
        edge("fallback", "region", "geo_exposure", weight=0.5),
        edge("fallback", "wide", "geo_exposure", weight=0.6),
    ]
    gdp = pd.DataFrame([
        {"country": "country", "region": region, "year": 2023, "share": share,
         "known_at": known, "source_doc": "gdp-vintage"}
        for region, share, known in [("region", 0.2, "2024-02-01"),
                                     ("wide", 0.1, "2024-02-01"),
                                     ("wide", 0.5, "2024-05-03")]
    ])
    out = score_shock(shock, pd.DataFrame(rows), ["direct", "fallback"],
                      region_gdp=gdp, draws=12).set_index(["entity_id", "channel"])
    assert out.loc[("direct", "geo"), "raw_score"] == pytest.approx(0.04)
    assert out.loc[("fallback", "geo"), "raw_score"] == pytest.approx(0.10)
    assert "gdp-vintage" in out.loc[("fallback", "geo"), "evidence"]


def test_contract_rows_are_trimmed_after_ranking_and_method_changes_with_reference():
    shock = Shock("country", "country", "demand_loss", "2024-05-01", "2024-05-02")
    refs = {"shock_aliases.tsv": "0" * 64, "region_membership.tsv": "1" * 64}
    rows = [
        edge("higher", "country", "geo_exposure", weight=0.5),
        edge("lower", "country", "geo_exposure", weight=0.2),
    ]
    out = build_shock_list(shock, pd.DataFrame(rows),
                           ["second", "higher", "first", "lower"], universe_name="liquid1000",
                           reference_digests=refs, run_at="2024-05-02T07:15Z", top_k=1, unknown_k=1)
    assert set(out.entity_id) == {"higher", "second"}
    assert out.n_universe.eq(4).all() and out.n_scored.eq(2).all()
    assert out.known_at.eq(pd.Timestamp("2024-05-02T07:15Z")).all()
    expected = {"order": "Int8", "sign": "Int8", "rank_p10": "Int32", "n_unknown": "Int32",
                "channel_rank": "Float32", "weight_imputed": "boolean",
                "known_at": "datetime64[us, UTC]", "evidence_known_at": "datetime64[us, UTC]"}
    assert out.dtypes.loc[list(expected)].astype(str).to_dict() == expected
    unknown = out.loc[out.state == "unknown"].iloc[0]
    assert pd.isna(unknown["order"]) and pd.isna(unknown["weight_imputed"])
    empty = build_shock_list(shock, pd.DataFrame(rows), [], universe_name="liquid1000",
                             reference_digests=refs, run_at="2024-05-02T07:15Z", top_k=1, unknown_k=1)
    schema = pa.Table.from_pandas(empty, preserve_index=False).schema
    assert schema.field("as_of").type == pa.date32()
    assert schema.field("evidence").type == pa.string()
    assert schema.field("evidence_known_at").type == pa.timestamp("us", tz="UTC")
    frozen = method_id(refs, top_k=1, unknown_k=1)
    assert out.method.eq(frozen).all()
    assert method_id(dict(refs, **{"region_membership.tsv": "2" * 64}), top_k=1, unknown_k=1) != frozen


def test_nonsector_io_uses_revenue_weighted_known_company_exposures():
    rows = [
        edge("a", "supplier-sector", "in_sector", valid_to=None),
        edge("b", "supplier-sector", "in_sector", valid_to=None),
        edge("unknown", "supplier-sector", "in_sector", valid_to=None),
        edge("target", "buying-sector", "in_sector", valid_to=None),
        edge("supplier-sector", "buying-sector", "io_flow", weight=0.2),
        edge("a", "country", "geo_exposure", weight=0.5),
        edge("b", "elsewhere", "geo_exposure", weight=0.1),
    ]
    revenue = pd.DataFrame([
        {"entity_id": name, "period_end": "2023-12-31", "revenue": amount,
         "known_at": known_at, "source_doc": "dated-revenue"}
        for name, amount, known_at in [("a", 200, "2024-03-01"), ("b", 800, "2024-03-01"),
                                       ("unknown", 400, "2024-03-01"), ("a", 400, "2024-06-01")]
    ])
    shock = Shock("country", "country", "supply_disruption", "2024-05-01", "2024-05-02")
    out = score_shock(shock, pd.DataFrame(rows), ["a", "b", "target", "unknown"], revenues=revenue,
                      draws=12).set_index(["entity_id", "channel"])
    assert out.loc[("target", "io"), "raw_score"] == pytest.approx(0.5 * 200 / 1000 * 0.2 * 0.5 * 0.60)
    assert "dated-revenue" in out.loc[("target", "io"), "evidence"]
    assert out.loc[("target", "combined"), "state"] == "unknown"


def test_io_includes_upstream_imputation_and_confidence_in_evidence():
    rows = [
        edge("buyer", "supplier", "customer_of", weight=None),
        edge("supplier", "supplying-sector", "in_sector", valid_to=None),
        edge("other", "upstream-sector", "in_sector", valid_to=None),
        edge("upstream-sector", "supplying-sector", "io_flow",
             weight=0.2, known_at="2024-04-05T14:00Z"),
    ]
    rows[0]["confidence"] = 0.4
    rows[0]["source_doc"] = "transaction-source"
    amounts = pd.DataFrame([
        {"entity_id": sector, "period": "2023-01-01", "gross_output": value,
         "known_at": "2024-04-05T14:00Z", "source_doc": "bea-output"}
        for sector, value in [("upstream-sector", 100), ("supplying-sector", 200)]
    ])
    revenues = pd.DataFrame([
        {"entity_id": "supplier", "period_end": "2023-12-31", "revenue": 1000,
         "known_at": "2024-04-10T12:00Z", "source_doc": "annual-result"},
    ])
    shock = Shock("buyer", "company", "demand_loss", "2024-05-01", "2024-05-02")
    result = score_shock(shock, pd.DataFrame(rows), ["supplier", "other"], gross_output=amounts,
                         revenues=revenues, draws=12).set_index(["entity_id", "channel"])
    row = result.loc[("other", "io")]
    assert row.weight_imputed
    assert row.confidence == pytest.approx(0.4)
    assert row.evidence.count("transaction-source") == 1
    assert row.evidence.count("bea-output") == 1
    assert row.evidence_known_at == pd.Timestamp("2024-04-10T12:00Z")


def test_recent_period_wins_over_a_later_correction_from_another_method():
    shock = Shock("country", "country", "demand_loss", "2024-06-01", "2024-06-02")
    old = edge("company", "country", "geo_exposure", weight=0.10,
               known_at="2024-05-15T14:00Z", valid_from="2022-07-01", valid_to="2023-07-01")
    current = edge("company", "country", "geo_exposure", weight=0.30,
                   valid_from="2023-01-01", valid_to="2024-01-01")
    future_revision = dict(current, weight=0.90, known_at=pd.Timestamp("2024-06-02T14:00Z"))
    old.update(method="other", source_doc="correction-ancienne")
    out = run(shock, [old, current, future_revision], ["company"])
    geo = out.loc[("company", "geo")]
    assert geo.raw_score == pytest.approx(0.30)
    assert geo.evidence == current["source_doc"]


def test_sector_revision_replaces_destination_in_same_interval():
    rows = [
        edge("company", "obsolete", "in_sector", valid_to=None),
        edge("company", "current", "in_sector", known_at="2024-04-25T14:00Z", valid_to=None),
        edge("company", "future", "in_sector", known_at="2024-04-28T14:00Z",
             valid_from="2024-06-01", valid_to=None),
    ]
    for sector, state in (("obsolete", "not_exposed"), ("current", "exposed"), ("future", "not_exposed")):
        shock = Shock(sector, "sector", "demand_loss", "2024-05-01", "2024-05-02")
        out = run(shock, rows, ["company"])
        assert out.loc[("company", "sector"), "state"] == state


def test_financial_sector_channel_is_first_order_with_two_path_hops():
    shock = Shock("node", "company", "financial", "2024-05-01", "2024-05-02")
    rows = [
        edge("company", "industry", "in_sector", valid_to=None),
        edge("node", "industry", "in_sector", valid_to=None),
        edge("company", "unrelated", "customer_of"),
    ]
    out = run(shock, rows, ["company"])
    for channel in ("sector", "combined"):
        record = out.loc[("company", channel)]
        assert record.order == 1
        assert record.path_hops == 2
        assert record.path_relations == "in_sector>in_sector"
    assert out.loc[("company", "combined"), "state"] == "exposed"
    sector_only = run(shock, rows[:2], ["company"])
    assert sector_only.loc[("company", "combined"), "state"] == "unknown"
    assert pd.isna(sector_only.loc[("company", "sector"), "channel_rank"])


def test_comovement_applies_cap_and_damping_to_one_neighbor():
    shock = Shock("node", "company", "financial", "2024-05-01", "2024-05-02")
    rows = [
        edge("node", "peer", "customer_of", weight=0.2),
        edge("other", "peer", "common_owner", weight=0.5),
    ]
    out = run(shock, rows, ["peer", "other"])
    move = out.loc[("other", "comovement")]
    assert move.raw_score == pytest.approx(0.2 * 0.60 * 0.5)
    assert move.order == 2
    assert pd.isna(move.channel_rank)


def test_shock_list_uses_full_new_york_day_and_main_channel_order():
    shock = Shock("country", "country", "demand_loss", "2024-05-01T12:00-04:00", "2024-05-02")
    rows = [
        edge("company", "country", "geo_exposure", known_at="2024-05-02T03:00Z"),
        edge("elsewhere", "other", "geo_exposure"),
    ]
    refs = {"shock_aliases.tsv": "0" * 64, "region_membership.tsv": "1" * 64}
    out = build_shock_list(shock, pd.DataFrame(rows), ["company", "elsewhere"],
                           universe_name="all", reference_digests=refs,
                           run_at="2024-05-02T04:15Z", top_k=2, unknown_k=0)
    combined = out[out.channel == "combined"].set_index("entity_id")
    assert combined.loc["company", "state"] == "exposed"
    assert combined.loc["elsewhere", "state"] == "not_exposed"
    assert combined.loc["elsewhere", "main_channel"] == "geo"
    assert combined.loc["elsewhere", "order"] == 1
    assert pd.isna(combined.loc["elsewhere", "evidence_known_at"])
    with pytest.raises(ValueError, match="timestamp at or after as_of"):
        build_shock_list(shock, pd.DataFrame(rows), ["company"], universe_name="all",
                         reference_digests=refs, run_at="2024-05-01T18:00Z", top_k=1, unknown_k=0)
