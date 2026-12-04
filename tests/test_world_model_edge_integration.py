"""Exercise the complete graph path with catalog manifests and Parquet shards."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pyarrow.parquet as pq
import pytest
from test_world_model import EDGES_SCHEMA, edge, utc, write_table

from pwb.world_model import WorldModel, WorldModelNotAvailable

FAMILIES = [
    ("InputOutput", "io_flow"), ("SupplyChain", "customer_of"), ("Geography", "geo_exposure"),
    ("Ownership", "common_owner"), ("TextSimilarity", "text_similar"), ("Technology", "tech_similar"),
    ("TextSimilarity", "text_change"),
]
PUBLISHED = [case for case in FAMILIES if case[0] not in {"SupplyChain", "TextSimilarity"}]


def generation_files(root, family, relation):
    current = "generations/v2/data/train-2020.parquet"
    old = "generations/v1/data/train-2020.parquet"
    later = "generations/v2/data/train-2022.parquet"
    table_dir = root / f"WorldModel-Edges-{family}"
    dst = "A" if relation == "text_change" else "B"
    initial = edge("A", dst, relation, "2019-01-01", "2021-01-01", "2020-03-01", "current", 0.3)
    future = edge("A", dst, relation, "2019-01-01", "2021-01-01", "2022-03-01", "current", 0.7)
    obsolete_src = "C" if relation == "text_change" else "A"
    obsolete = edge(obsolete_src, "C", relation, "2019-01-01", "2021-01-01", "2020-02-01", "obsolete", 0.9)
    write_table(table_dir / "generations/v2/data", [initial, future], EDGES_SCHEMA)
    write_table(table_dir / "generations/v1/data", [obsolete], EDGES_SCHEMA)
    manifest = {
        "current": "v2",
        "generations": [{"vintage": "v1", "files": {old: "digest"}},
                        {"vintage": "v2", "files": {current: "digest", later: "digest"}}],
    }
    (table_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return table_dir, [current, old, later, "manifest.json"]


def pinned_hub(monkeypatch, table_dir, files, pinned_revision="ac01cafe"):
    trace = []

    def dataset_info(_api, repo_id, *, revision):
        assert repo_id == f"paperswithbacktest/{table_dir.name}" and revision == pinned_revision
        return SimpleNamespace(sha=revision, siblings=[SimpleNamespace(rfilename=p) for p in files])

    def download(*, repo_id, repo_type, filename, revision, token):
        assert repo_id == f"paperswithbacktest/{table_dir.name}" and repo_type == "dataset"
        assert revision == pinned_revision
        trace.append(filename)
        return str(table_dir / filename)

    monkeypatch.setattr("huggingface_hub.HfApi.dataset_info", dataset_info)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    monkeypatch.delenv("PWB_WORLD_MODEL_DIR", raising=False)
    return WorldModel(revision={table_dir.name: pinned_revision}), trace


@pytest.mark.parametrize("family,relation", FAMILIES)
def test_get_graph_reads_only_current_generation_and_visible_rows(tmp_path, monkeypatch, family, relation):
    table_dir, files = generation_files(tmp_path, family, relation)
    hub, trace = pinned_hub(monkeypatch, table_dir, files)
    expected = hub.get_graph("2020-06-01", relations=relation, method="all", families=[family])
    dst = "A" if relation == "text_change" else "B"
    assert list(expected[["src", "dst", "method"]].itertuples(index=False, name=None)) == [("A", dst, "current")]
    assert trace == ["manifest.json", files[0]]
    assert expected.iloc[0]["weight"] == pytest.approx(0.3)
    assert hub.get_graph("2020-02-28", relations=relation, families=[family]).empty
    local = WorldModel(local_dir=tmp_path)
    pd.testing.assert_frame_equal(
        local.get_graph("2020-06-01", relations=relation, method="all", families=[family]), expected,
    )
    later = local.get_graph("2022-04-01", relations=relation, method="current", families=[family], period="latest_known")
    assert later.iloc[0]["weight"] == pytest.approx(0.7)


def test_get_graph_rejects_an_incomplete_current_generation(tmp_path, monkeypatch):
    table_dir, files = generation_files(tmp_path, "Geography", "geo_exposure")
    hub, _trace = pinned_hub(monkeypatch, table_dir, files[1:])
    with pytest.raises(WorldModelNotAvailable, match="lists missing shards"):
        hub.get_graph("2020-06-01", families=["Geography"])
    (table_dir / files[0]).unlink()
    with pytest.raises(WorldModelNotAvailable, match="missing or invalid Parquet paths"):
        WorldModel(local_dir=tmp_path).get_graph("2020-06-01", families=["Geography"])


def test_bea_manifest_keeps_historical_editions_visible_at_their_publication(tmp_path, monkeypatch):
    family = "InputOutput"
    table_dir = tmp_path / f"WorldModel-Edges-{family}"
    editions = [("bea_2014_archive", "2014-11-13", "2013-01-01", "2014-01-01", 0.3),
                ("bea_2018_archive", "2018-11-01", "2017-01-01", "2018-01-01", 0.7)]
    entries = []
    for method, publication, start, end, weight in editions:
        prefix = f"generations/{method}/data"
        write_table(table_dir / prefix, [edge("A", "B", "io_flow", start, end, publication, method, weight)],
                    EDGES_SCHEMA)
        shard = f"{prefix}/train-{publication[:4]}.parquet"
        entries.append({"method": method, "known_at": utc(publication).isoformat(), "files": {shard: "digest"}})
    archived, current = [next(iter(entry["files"])) for entry in entries]
    # The current edition was published first to this repository. The archive was appended later.
    manifest = {"current": editions[1][0], "generations": entries[::-1]}
    (table_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    hub, trace = pinned_hub(monkeypatch, table_dir, [archived, current, "manifest.json"])
    filters = {"relations": "io_flow", "families": [family], "period": "latest_known"}
    assert hub.get_graph("2014-11-12", **filters).empty
    assert hub.get_graph("2017-06-30", **filters)["method"].tolist() == [editions[0][0]]
    assert current not in trace
    previous = hub.get_graph("2018-10-31", **filters)
    assert previous["method"].tolist() == [editions[0][0]]
    published = hub.get_graph("2018-11-01", **filters)
    assert published["method"].tolist() == [editions[1][0]]
    assert hub.get_graph("2018-11-01", method=editions[0][0], **filters)["weight"].item() == pytest.approx(0.3)
    local = WorldModel(local_dir=tmp_path)
    pd.testing.assert_frame_equal(local.get_graph("2018-10-31", **filters), previous)


@pytest.mark.parametrize("family,relation", PUBLISHED)
def test_get_graph_against_audited_parquet(family, relation, monkeypatch):
    root = os.getenv("PWB_WORLD_MODEL_AUDIT_DIR")
    if not root:
        pytest.skip("PWB_WORLD_MODEL_AUDIT_DIR must contain the local C64 audit copies")
    table_dir = Path(root) / f"WorldModel-Edges-{family}"
    selection = json.loads((table_dir / "selection.json").read_text(encoding="utf-8"))
    files = sorted(selection["parquet"])
    model, trace = pinned_hub(monkeypatch, table_dir, files + ["manifest.json"], selection["revision"])
    sample = next(pq.ParquetFile(table_dir / files[0]).iter_batches(batch_size=1)).to_pylist()[0]
    cutoff = pd.Timestamp(sample["known_at"])
    selected = model.get_graph(cutoff, relations=relation, method=sample["method"], families=[family], period="latest_known")
    assert not selected.empty
    assert selected["relation"].eq(relation).all()
    assert selected["method"].eq(sample["method"]).all()
    assert selected["known_at"].le(cutoff).all()
    assert set(trace) <= set(files) | {"manifest.json"}
    assert files[0] in trace and "manifest.json" in trace
