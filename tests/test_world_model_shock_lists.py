from datetime import date, datetime, timezone

import pandas as pd
import pytest
from pwb.world_model.shock_lists import ShockComponent, simulate_shock

METHOD = "shock:v1:1234abcd"
MARCH = date(2026, 3, 31)
APRIL = date(2026, 4, 30)
PUBLISHED = datetime(2026, 4, 3, tzinfo=timezone.utc)
LATER = datetime(2026, 4, 21, tzinfo=timezone.utc)
EVIDENCE = datetime(2026, 3, 20, tzinfo=timezone.utc)
LOSS = "demand_loss"
OFFER = "supply_disruption"


def stored_list(node, kind, day, published, impact, sign):
    args = {
        "shock_node": node, "shock_type": kind, "as_of": day, "universe": "liquid1000",
        "known_at": published, "method": METHOD, "n_universe": 1000, "n_scored": 1,
        "n_unknown": 999, "rank_p10": None, "rank_p90": None, "main_channel": "geo",
        "path": f"A>{node}", "path_relations": "geo_exposure", "evidence": "EDGAR evidence",
        "evidence_known_at": EVIDENCE, "confidence": 0.9, "weight_imputed": False,
    }
    return [
        {**args, "entity_id": "A", "state": "exposed", "channel": "geo", "order": 1,
         "raw_score": impact, "sign": sign, "score": None, "channel_rank": 1.0},
        {**args, "entity_id": "A", "state": "exposed", "channel": "combined", "order": 1,
         "raw_score": None, "sign": sign, "score": 65.0, "channel_rank": None},
        {**args, "entity_id": "MISSING", "state": "unknown", "channel": "combined", "order": None,
         "raw_score": None, "sign": None, "score": None, "channel_rank": None,
         "path": None, "evidence": None, "evidence_known_at": None, "path_relations": None},
    ]


def write_shards(tmp_path, rows):
    path = tmp_path / "train-2026.parquet"
    pd.DataFrame(rows).to_parquet(path, index=False)
    return path


def test_unit_list_returns_stored_ranks_and_separates_unknown(tmp_path):
    path = write_shards(tmp_path, stored_list("X", LOSS, MARCH, PUBLISHED, 0.4, -1))
    value = simulate_shock(path, [ShockComponent("X", LOSS)], as_of=date(2026, 4, 10), method=METHOD)
    assert value["snapshot_as_of"] == MARCH and value["stored_ranks"]
    assert value["ranked"]["score"].tolist() == [65]
    assert value["ranked"]["evidence"].tolist() == ["EDGAR evidence"]
    assert value["unknown"]["entity_id"].tolist() == ["MISSING"]
    assert value["coverage"]["n_unknown"].tolist() == [999]


def test_composite_uses_common_month_and_latest_visible_generation(tmp_path):
    rows = stored_list("X", LOSS, MARCH, PUBLISHED, 0.4, -1)
    rows += stored_list("X", LOSS, MARCH, LATER, 0.7, -1)
    rows += stored_list("Y", OFFER, MARCH, PUBLISHED, 0.2, 1)
    rows += stored_list("X", LOSS, APRIL, datetime(2026, 5, 2, tzinfo=timezone.utc), 0.1, -1)
    path = write_shards(tmp_path, rows)
    parts = [ShockComponent("X", LOSS), ShockComponent("Y", OFFER, 2)]
    result = simulate_shock(path, parts, as_of=APRIL, method=METHOD)
    assert result["snapshot_as_of"] == MARCH and not result["stored_ranks"]
    assert result["ranked"]["net_impact"].tolist() == pytest.approx([-0.3])
    prior = simulate_shock(
        path, parts, as_of=APRIL, method=METHOD, available_at=datetime(2026, 4, 15, tzinfo=timezone.utc),
    )
    assert prior["ranked"]["net_impact"].tolist() == pytest.approx([0])
    assert prior["ranked"]["state"].tolist() == ["exposed"]
    assert prior["unknown"]["entity_id"].tolist() == ["MISSING"]


def test_future_proof_and_absent_common_month_are_rejected(tmp_path):
    rows = stored_list("X", LOSS, MARCH, PUBLISHED, 0.4, -1)
    rows[0]["evidence_known_at"] = datetime(2026, 4, 1, 4, tzinfo=timezone.utc)
    path = write_shards(tmp_path, rows)
    with pytest.raises(ValueError, match="evidence"):
        simulate_shock(path, [ShockComponent("X", LOSS)], as_of=MARCH, method=METHOD)
    with pytest.raises(LookupError, match="no point-in-time"):
        simulate_shock(path, [ShockComponent("Y", LOSS)], as_of=MARCH, method=METHOD)


def test_channel_filter_keeps_known_companies_and_unscored_unknown_separate(tmp_path):
    path = write_shards(tmp_path, stored_list("X", LOSS, MARCH, PUBLISHED, 0.4, -1))
    value = simulate_shock(
        path, [ShockComponent("X", LOSS)], as_of=MARCH, method=METHOD,
        channels=["sector"], max_hops=1,
    )
    assert value["ranked"]["state"].tolist() == ["not_exposed"]
    assert value["ranked"]["score"].isna().all()
    assert value["unknown"]["entity_id"].tolist() == ["MISSING"]
