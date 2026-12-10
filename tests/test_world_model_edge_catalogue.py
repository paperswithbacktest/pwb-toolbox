"""Exercise the normal get_graph entry point on the unified local catalogue."""

import json
from types import SimpleNamespace

import pyarrow as pa
import pytest
from pandas.testing import assert_frame_equal
from test_world_model import EDGES_SCHEMA, edge, write_table

from pwb.world_model import WorldModel, WorldModelNotAvailable


def _catalogue(root, rows, family="SupplyChain"):
    candidate = root / "WorldModel-Edges"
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


def test_pinned_hub_catalogue_downloads_only_visible_family_shards(tmp_path, monkeypatch):
    import huggingface_hub

    rows = [
        {**edge("A", "B", "customer_of", "2020-01-01", None, "2020-06-02"), "resolution": "parent"},
        {**edge("A", "B", "customer_of", "2020-01-01", None, "2021-01-02", weight=0.25), "resolution": "segment"},
    ]
    receipt, manifest, schema = _catalogue(tmp_path, rows)
    spec = manifest["families"]["SupplyChain"]["generations"]["verified"]
    first, future = sorted(spec["files"])
    revision = "a" * 40
    requested = []

    def dataset_info(repo_id, *, revision):
        requested.append((repo_id, revision, "info"))
        return SimpleNamespace(sha=revision, siblings=[SimpleNamespace(rfilename=p) for p in (first, future)])

    def download(*, repo_id, filename, revision, **kwargs):
        requested.append((repo_id, revision, filename))
        return receipt.parent / filename

    monkeypatch.delenv("PWB_WORLD_MODEL_DIR", raising=False)
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda **kwargs: SimpleNamespace(dataset_info=dataset_info))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    model = WorldModel(revision={"WorldModel-Edges": revision}, token="example")
    assert model.edge_families() == ["WorldModel-Edges-SupplyChain"]
    result = model.get_graph("2020-12-01", families=["SupplyChain"], columns=["resolution"])
    assert result[["src", "dst", "resolution"]].values.tolist() == [["A", "B", "parent"]]
    repo = "paperswithbacktest/WorldModel-Edges"
    assert requested == [(repo, revision, path) for path in ("info", "manifest.json", first)]

    past = WorldModel(revision={"WorldModel-Edges": revision, "WorldModel-Edges-SupplyChain": "b" * 40}, token="example")
    legacy = write_table(tmp_path / "legacy", rows, schema)
    monkeypatch.setattr(past.source, "files", WorldModel(tables={"WorldModel-Edges-SupplyChain": legacy}).source.files)
    assert_frame_equal(result, past.get_graph("2020-12-01", families=["SupplyChain"], columns=["resolution"]))
    assert len(requested) == 3


def test_strategy_family_read_keeps_the_legacy_sign_dtype(tmp_path):
    # The per-family Strategy repository also held entity rows (null sign), so an
    # unfiltered read returned sign as float64; a relation filter dropped them (int8).
    rows = [{**edge("S1", "S2", "nav_corr", "2026-01-01", None, "2026-11-27"), "sign": 1, "resolution": None},
            {**edge("S1", "S3", "nav_corr", "2026-01-01", None, "2026-11-27"), "sign": -1, "resolution": None}]
    _catalogue(tmp_path, rows, family="Strategy")
    model = WorldModel(local_dir=tmp_path)
    by_family = model.get_graph("2026-12-08", families=["Strategy"], period="latest_known")
    assert str(by_family["sign"].dtype) == "float64"
    assert sorted(by_family["sign"].tolist()) == [-1.0, 1.0]
    by_relation = model.get_graph("2026-12-08", relations=["nav_corr"], families=["Strategy"],
                                  period="latest_known")
    assert str(by_relation["sign"].dtype) == "int8"


def test_hub_reads_the_pinned_consolidated_store_by_default(tmp_path, monkeypatch):
    import huggingface_hub

    from pwb.world_model._source import DEFAULT_EDGES_REVISION

    rows = [{**edge("A", "B", "customer_of", "2020-01-01", None, "2020-06-02"), "resolution": "parent"}]
    receipt, manifest, _ = _catalogue(tmp_path, rows)
    (first,) = manifest["families"]["SupplyChain"]["generations"]["verified"]["files"]
    requested = []

    def dataset_info(repo_id, *, revision):
        requested.append((repo_id, revision))
        return SimpleNamespace(sha=revision, siblings=[SimpleNamespace(rfilename=first)])

    def download(*, repo_id, filename, revision, **kwargs):
        return receipt.parent / filename

    listed = [SimpleNamespace(id=f"paperswithbacktest/WorldModel-Edges-{name}")
              for name in ("Research", "SupplyChain", "TextSimilarity")]
    api = SimpleNamespace(dataset_info=dataset_info, list_datasets=lambda **kwargs: listed)
    monkeypatch.delenv("PWB_WORLD_MODEL_DIR", raising=False)
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda **kwargs: api)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)

    model = WorldModel(token="example")
    # Research and TextSimilarity are not in the store: still listed, read from their repositories.
    assert model.edge_families() == [f"WorldModel-Edges-{name}" for name in ("Research", "SupplyChain",
                                                                             "TextSimilarity")]
    assert model.source.unified_edge_files("WorldModel-Edges-TextSimilarity", 2026) is None
    assert model.source.unified_edge_files("WorldModel-Edges-Research", 2026) is None
    result = model.get_graph("2020-12-01", families=["SupplyChain"])
    assert result[["src", "dst"]].values.tolist() == [["A", "B"]]
    assert requested == [("paperswithbacktest/WorldModel-Edges", DEFAULT_EDGES_REVISION)]

    # Other tables pinned by the caller keep the consolidated default.
    pinned = WorldModel(revision={"WorldModel-Identifiers": "c" * 40}, token="example")
    assert pinned.source.revision["WorldModel-Edges"] == DEFAULT_EDGES_REVISION

    # Rollback: the per-family repositories, listed from the Hub.
    legacy = WorldModel(revision={"WorldModel-Edges": None}, token="example")
    assert legacy.source.unified_edge_files("WorldModel-Edges-SupplyChain", 2020) is None
    assert legacy.edge_families() == [f"WorldModel-Edges-{name}" for name in ("Research", "SupplyChain",
                                                                              "TextSimilarity")]
    assert len(requested) == 1


def test_evidence_read_without_visible_edges_keeps_the_legacy_typed_frame(tmp_path):
    # Between the legacy Evidence entity rows (2026-09-12) and its first edges, the
    # per-family read returned an empty frame typed by those rows (sign float64).
    _catalogue(tmp_path, [{**edge("P1", "S1", "replicates", "2026-01-01", None, "2026-11-23"),
                           "sign": 1, "resolution": None}], family="Evidence")
    model = WorldModel(local_dir=tmp_path)
    typed = model.get_graph("2026-11-15", families=["Evidence"])
    assert typed.empty
    assert (str(typed["sign"].dtype), str(typed["weight"].dtype)) == ("float64", "float32")
    untyped = model.get_graph("2026-09-01", families=["Evidence"])
    assert untyped.empty and str(untyped["weight"].dtype) == "object"
    assert str(model.get_graph("2026-12-01", families=["Evidence"])["sign"].dtype) == "float64"


def test_family_read_older_than_every_store_shard_keeps_the_legacy_typed_frame(tmp_path):
    # Legacy Events entity rows start in 1974, its edges (and the store's shards) in 1994.
    _catalogue(tmp_path, [{**edge("E1", "C1", "concerns", "1994-02-05", None, "1994-02-05"),
                           "resolution": None}], family="Events")
    typed = WorldModel(local_dir=tmp_path).get_graph("1985-01-02", families=["Events"])
    assert typed.empty
    assert (str(typed["sign"].dtype), str(typed["weight"].dtype)) == ("float64", "float32")
