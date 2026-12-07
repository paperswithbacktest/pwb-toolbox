"""Public-reader regression tests for the linked SecurityMaster projection."""

from datetime import date, datetime, timezone

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pwb.world_model import WorldModelNotAvailable, WorldModelUnpublished, security_master
from pwb.world_model._security_recipe import SECURITY_MASTER
from pwb.world_model.reader import WorldModel


def write_master(root):
    table = root / "Stocks-Daily-SecurityMaster"
    edition = table / "20261206T222000Z"
    (edition / "data").mkdir(parents=True)
    (edition / "manifest.json").write_text('{"kind": "linked"}')
    dates = date.fromisoformat

    def row(issuer, security, figi, start, end, know):
        return {
            "entity_id": issuer, "security_entity_id": security, "share_class_figi": figi,
            "ticker": "EQR" if start.startswith("2024") else "VMRK",
            "cik": "0000906107", "composite_figi": "COMPOSITE", "cusip": "123456789",
            "valid_from": dates(start), "valid_to": dates(end) if end else None,
            "known_at": datetime.fromisoformat(know).replace(tzinfo=timezone.utc),
        }
    pq.write_table(pa.Table.from_pylist([
        row("company", "class-a", "FIGI-A", "2024-01-01", "2025-03-01", "2024-01-02"),
        row("company", "class-a", "FIGI-A", "2025-03-01", None, "2025-03-02"),
        row("contested", "class-a", "FIGI-A", "2025-04-01", "2025-05-01", "2025-06-03T16:00:00"),
        row("company", "class-b", "FIGI-B", "2025-01-01", None, "2025-01-02"),
        row("missing", None, None, "2024-01-01", None, "2024-01-02"),
    ]), edition / "data" / "train.parquet")
    (edition / "price-series").mkdir()
    pq.write_table(pa.Table.from_pylist([{
        "series_symbol": "EQR", "preferred_series_symbol": "VMRK", "entity_id": "company",
        "composite_figi": "COMPOSITE", "valid_from": dates("2024-01-01"), "valid_to": dates("2025-03-01"),
        "known_at": datetime(2025, 3, 2, tzinfo=timezone.utc), "requires_successor_observation": True,
    }]), edition / "price-series" / "train.parquet")
    return edition


def test_issuer_of_preserves_class_continuity_through_a_rename(tmp_path):
    write_master(tmp_path)
    model = WorldModel(local_dir=tmp_path)
    assert model.get_graph("2023-12-31", relations="issuer_of").empty
    early = model.get_graph("2024-01-02", relations="issuer_of")
    assert list(zip(early.src, early.dst)) == [("company", "class-a")]
    joined = model.get_graph("2025-03-02", relations="issuer_of", period="latest_known")
    assert str(joined.set_index("dst").loc["class-a", "valid_from"].date()) == "2024-01-01"
    earlier_day = model.get_graph("2025-06-03", relations="issuer_of", date="2024-03-15")
    assert list(earlier_day.dst) == ["class-a"]
    assert earlier_day.iloc[0].method == "reference:v0.2"
    assert earlier_day.iloc[0].source_doc == "FIGI-A"


def test_retroactive_conflict_is_exposed_only_once_known_and_only_in_its_interval(tmp_path):
    write_master(tmp_path)
    model = WorldModel(local_dir=tmp_path)

    def classes(cutoff, day):
        return list(model.get_graph(cutoff, relations="issuer_of", date=day).dst)

    assert classes("2025-06-02", "2025-04-02") == ["class-a", "class-b"]
    assert classes("2025-06-03", "2025-04-02") == ["class-b"]
    assert classes("2025-06-03", "2025-05-01") == ["class-a", "class-b"]
    assert model.get_graph("2025-06-03", relations="issuer_of", method="unavailable").empty


def stored_edge(root, family, relation, dst):
    folder = root / ("WorldModel-Edges-" + family)
    folder.mkdir()
    pq.write_table(pa.Table.from_pylist([{
        "src": "old-issuer", "dst": dst, "relation": relation, "weight": 1.0, "sign": None,
        "valid_from": date(2019, 1, 1), "valid_to": None,
        "known_at": datetime(2020, 1, 1, tzinfo=timezone.utc), "source": "stored",
        "source_doc": "published reference", "confidence": 1.0, "method": "reference:v0.2",
        "evidence": "Archived test edge.",
    }]), folder / "train.parquet")


def test_existing_issuer_edges_survive_the_arrival_of_a_linked_snapshot(tmp_path):
    stored_edge(tmp_path, "Reference", "issuer_of", "old-class")
    model = WorldModel(local_dir=tmp_path)
    assert model.get_graph("2020-12-31", relations="issuer_of").dst.tolist() == ["old-class"]
    write_master(tmp_path)
    for as_of in ("2020-12-31", "2026-03-31"):
        assert model.get_graph(as_of, relations="issuer_of").dst.tolist() == ["old-class"]
        assert model.get_graph(as_of, relations="issuer_of", families=["Reference"]).dst.tolist() == ["old-class"]


def test_mixed_relations_keep_stored_edges_and_derive_only_missing_issuer_links(tmp_path):
    stored_edge(tmp_path, "SupplyChain", "customer_of", "customer")
    write_master(tmp_path)
    model = WorldModel(local_dir=tmp_path)
    requests = ["issuer_of", "customer_of"]
    result = model.get_graph("2025-03-02", relations=requests)
    assert set(zip(result.relation, result.dst)) == {
        ("issuer_of", "class-a"), ("issuer_of", "class-b"), ("customer_of", "customer"),
    }
    limited = model.get_graph("2025-03-02", relations=requests, families=["SupplyChain"])
    assert limited.relation.tolist() == ["customer_of"]


def test_missing_security_master_and_broken_catalog_have_distinct_errors(tmp_path):
    model = WorldModel(local_dir=tmp_path)
    with pytest.raises(WorldModelUnpublished, match="Stocks-Daily-SecurityMaster"):
        model.security_master("2026-01-01")
    edition = write_master(tmp_path)
    manifest = edition / "manifest.json"
    manifest.write_text("{ broken")
    with pytest.raises(WorldModelNotAvailable, match="Stocks-Daily-SecurityMaster.*unreadable"):
        model.get_graph("2026-01-01", relations="issuer_of")
    manifest.write_text('{"current":"v1","generations":[{"vintage":"v1","files":["data/missing.parquet"]}]}')
    with pytest.raises(WorldModelNotAvailable, match="Stocks-Daily-SecurityMaster.*missing"):
        model.security_master("2026-01-01")


def test_security_master_public_entry_point_reads_each_partition_separately(tmp_path):
    write_master(tmp_path)
    assert set(security_master("2024-05-01", local_dir=tmp_path).ticker) == {"EQR"}
    early = security_master("2024-05-01", price_series=True, local_dir=tmp_path)
    assert early.empty
    prices = security_master("2025-06-03", price_series=True, local_dir=tmp_path)
    assert list(zip(prices.series_symbol, prices.preferred_series_symbol)) == [("EQR", "VMRK")]
    assert prices.requires_successor_observation.tolist() == [True]


def test_hub_downloads_only_the_requested_security_partition(monkeypatch):
    from pwb.world_model._security_recipe import SECURITY_MASTER
    from pwb.world_model._source import HubSource

    calls = []

    def download(*, filename, **kwargs):
        calls.append(filename)
        return filename

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    source = HubSource()
    source._snapshots[SECURITY_MASTER] = ("abc", [
        "data/train-2023.parquet", "data/train-2025.parquet", "price-series/train-2023.parquet",
        "security-entities/train-2023.parquet",
    ])
    assert source.files(SECURITY_MASTER, max_year=2023, subdirectory="data") == ["data/train-2023.parquet"]
    assert calls == ["data/train-2023.parquet"]


def test_security_master_reads_the_catalogue_dataset():
    # Name confirmed by Édouard on 7 Dec 2026 (data-api #283): public gated catalogue dataset.
    assert SECURITY_MASTER == "Stocks-Daily-SecurityMaster"


def _hub_error(cls, status):
    """A huggingface_hub HTTP error with a status, built without a live response."""
    from types import SimpleNamespace

    error = cls.__new__(cls)
    Exception.__init__(error, f"HTTP {status}")
    error.response = SimpleNamespace(status_code=status, headers={})
    return error


def _gated_master(monkeypatch, *, snapshot_error=None, download_error=None):
    from pwb.world_model._source import HubSource

    files = ["manifest.json", "data/train-2026.parquet"]
    monkeypatch.setattr("pwb.datasets._hub_snapshot",
                        lambda repo_id, token: (_ for _ in ()).throw(snapshot_error) if snapshot_error
                        else ("abc12345", files))

    def download(**kwargs):
        raise download_error

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    return HubSource(token=None).files(SECURITY_MASTER)


def test_gated_repository_asks_for_an_access_request(monkeypatch):
    from huggingface_hub.errors import GatedRepoError

    from pwb.world_model import WorldModelAccessNotGranted

    # Listing a public gated repository succeeds; the refusal comes with the first file.
    with pytest.raises(WorldModelAccessNotGranted,
                       match=r"access not granted yet\. Request access on "
                             r"https://huggingface\.co/datasets/paperswithbacktest/Stocks-Daily-SecurityMaster"):
        _gated_master(monkeypatch, download_error=_hub_error(GatedRepoError, 401))
    # A bare 403 from the Hub is the same refusal, even without the typed error.
    from huggingface_hub.errors import HfHubHTTPError

    with pytest.raises(WorldModelAccessNotGranted):
        _gated_master(monkeypatch, snapshot_error=_hub_error(HfHubHTTPError, 403))


def test_private_repository_is_not_reported_as_an_access_request(monkeypatch):
    from huggingface_hub.errors import HfHubHTTPError

    from pwb.world_model import WorldModelAccessNotGranted

    with pytest.raises(WorldModelNotAvailable, match="private or this token cannot read it") as raised:
        _gated_master(monkeypatch, snapshot_error=_hub_error(HfHubHTTPError, 401))
    assert not isinstance(raised.value, WorldModelAccessNotGranted)
    with pytest.raises(WorldModelNotAvailable, match="could not read the catalog manifest") as raised:
        _gated_master(monkeypatch, download_error=_hub_error(HfHubHTTPError, 500))
    assert not isinstance(raised.value, WorldModelAccessNotGranted)
