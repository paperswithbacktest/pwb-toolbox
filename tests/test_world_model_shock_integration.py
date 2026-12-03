"""Reproduce the local data-api producer to toolbox reader recipe."""

import os
from datetime import date, timedelta
from pathlib import Path
from runpy import run_path

import pytest

from pwb.world_model.shock_lists import ShockComponent, simulate_shock


def test_reads_shards_produced_by_data_api(tmp_path, monkeypatch):
    checkout = os.environ.get("PWB_DATA_API_CHECKOUT")
    if not checkout:
        pytest.skip("set PWB_DATA_API_CHECKOUT to a checkout containing data-api #236")
    dags = Path(checkout).resolve() / "services" / "airflow" / "dags"
    monkeypatch.syspath_prepend(str(dags))
    fixture = run_path(str(dags / "tests" / "world_model" / "test_wm9_shock_exposure.py"))

    month = fixture["month"](tmp_path, "2022-12-31")
    manifest = fixture["write_manifest"](tmp_path, [month])
    out = tmp_path / "out"
    published = fixture["RUN_AT"]
    generation = fixture["stage"](manifest, out, run_at=published)
    shards = out / generation["input_sha256"] / "data"

    components = [ShockComponent(fixture["COUNTRY"], "demand_loss")]
    options = {"as_of": date(2023, 1, 7), "method": generation["method"]}
    with pytest.raises(LookupError, match="no point-in-time"):
        simulate_shock(shards, components, available_at=published - timedelta(seconds=1), **options)

    result = simulate_shock(shards, components, available_at=published, **options)
    assert result["snapshot_as_of"] == date(2022, 12, 31)
    assert result["stored_ranks"]
    assert result["ranked"]["entity_id"].tolist() == fixture["FIRMS"][:2]
    assert result["ranked"].iloc[0].evidence == "eligible-disclosure"
    assert result["unknown"]["entity_id"].tolist() == fixture["FIRMS"][2:3]
    assert result["coverage"]["n_universe"].tolist() == [4]
