"""Exercise the normal get_graph entry point on the unified local catalogue."""

import json

import pyarrow as pa
import pytest
from pandas.testing import assert_frame_equal
from test_world_model import EDGES_SCHEMA, edge, write_table

from pwb.world_model import WorldModel, WorldModelNotAvailable


def _catalogue(root, rows):
    candidate = root / "WorldModel-Edges"
    family = "SupplyChain"
    prefix = f"family={family}/generation=verified"
    resolved = EDGES_SCHEMA.append(pa.field("resolution", pa.string()))
    schema = resolved.append(pa.field("family", pa.string(), nullable=False))
    folder = write_table(candidate / prefix, [{**row, "family": family} for row in rows], schema)
    entry = {"id": "verified", "parity": {"missing": 0, "extra": 0}, "files": {
        f"{prefix}/{path.name}": "0" * 64 for path in folder.glob("*.parquet")
    }}
    manifest = {"schema_version": 1, "families": {family: {"current": "verified", "generations": {"verified": entry}}}}
    receipt = candidate / "manifest.json"
    receipt.write_text(json.dumps(manifest))
    return receipt, manifest, resolved


def test_unified_reader_keeps_dates_methods_and_requested_resolution(tmp_path):
    rows = [
        {**edge("A", "B", "customer_of", "2020-01-01", "2021-01-01", "2020-06-02"), "resolution": "parent"},
        {**edge("A", "B", "customer_of", "2020-01-01", "2021-01-01", "2021-01-02", weight=0.25),
         "resolution": "segment"},
    ]
    _, _, schema = _catalogue(tmp_path / "unified", rows)
    write_table(tmp_path / "unified" / "WorldModel-Edges-Research",
                [edge("Paper-A", "Paper-B", "text_similar", "2020-01-01", None, "2020-06-02")], EDGES_SCHEMA)
    legacy = write_table(tmp_path / "legacy" / "WorldModel-Edges-SupplyChain", rows, schema)
    old = WorldModel(local_dir=tmp_path / "legacy")
    new = WorldModel(local_dir=tmp_path / "unified")
    assert new.edge_families() == ["WorldModel-Edges-Research", "WorldModel-Edges-SupplyChain"]
    for day in ("2020-06-01", "2020-06-02", "2021-01-03"):
        common = {"relations": "customer_of", "method": "xbrl_v1", "families": ["SupplyChain"],
                  "period": "latest_known", "columns": ["resolution"]}
        assert_frame_equal(old.get_graph(day, **common), new.get_graph(day, **common))
    mixed = new.get_graph("2020-12-01")
    assert set(mixed["relation"]) == {"text_similar", "customer_of"}
    assert "family" not in mixed.columns
    with pytest.raises(ValueError, match="edge column"):
        new.get_graph("2020-12-01", families=["SupplyChain"], columns=["family"])

    pinned = WorldModel(local_dir=tmp_path / "unified", tables={"WorldModel-Edges-SupplyChain": legacy})
    assert_frame_equal(old.get_graph("2020-12-01"), pinned.get_graph("2020-12-01", families=["SupplyChain"]))


def test_unified_reader_rejects_an_unverified_family_generation(tmp_path):
    rows = [{**edge("A", "B", "customer_of", "2020-01-01", None, "2020-06-02"), "resolution": None}]
    receipt, manifest, _ = _catalogue(tmp_path, rows)
    manifest["families"]["SupplyChain"]["generations"]["verified"]["parity"]["extra"] = 1
    receipt.write_text(json.dumps(manifest))
    with pytest.raises(WorldModelNotAvailable, match="unreadable current SupplyChain"):
        WorldModel(local_dir=tmp_path).get_graph("2020-12-01", families=["SupplyChain"])
