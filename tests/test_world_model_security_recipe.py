"""Public-reader regression tests for the linked SecurityMaster projection."""

from datetime import date, datetime, timezone
from types import SimpleNamespace

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pwb.world_model import WorldModelNotAvailable, WorldModelUnpublished, security_master
from pwb.world_model._security_recipe import SECURITY_MASTER
from pwb.world_model.reader import WorldModel

BOUNDARY_FORMAT = {b"pwb.security_master.known_at": b"dated_evidence_versions_v2"}


def write_shard(rows, path, *, certified=True):
    table = pa.Table.from_pylist(rows)
    if certified:
        table = table.replace_schema_metadata(BOUNDARY_FORMAT)
    pq.write_table(table, path)


def write_master(root):
    table = root / SECURITY_MASTER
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
    write_shard([
        row("company", "class-a", "FIGI-A", "2024-01-01", "2025-03-01", "2024-01-02"),
        row("company", "class-a", "FIGI-A", "2025-03-01", None, "2025-03-02"),
        row("contested", "class-a", "FIGI-A", "2025-04-01", "2025-05-01", "2025-06-03T16:00:00"),
        row("company", "class-b", "FIGI-B", "2025-01-01", None, "2025-01-02"),
        row("missing", None, None, "2024-01-01", None, "2024-01-02"),
    ], edition / "data" / "train.parquet")
    (edition / "price-series").mkdir()
    write_shard([{
        "series_symbol": "EQR", "preferred_series_symbol": "VMRK", "entity_id": "company",
        "composite_figi": "COMPOSITE", "valid_from": dates("2024-01-01"), "valid_to": dates("2025-03-01"),
        "known_at": datetime(2025, 3, 2, tzinfo=timezone.utc), "requires_successor_observation": True,
        "series_status": "retired_duplicate", "duplicate_of": None,
    }], edition / "price-series" / "train.parquet")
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
    with pytest.raises(WorldModelUnpublished, match=SECURITY_MASTER):
        model.security_master("2026-01-01")
    edition = write_master(tmp_path)
    manifest = edition / "manifest.json"
    manifest.write_text("{ broken")
    with pytest.raises(WorldModelNotAvailable, match=f"{SECURITY_MASTER}.*unreadable"):
        model.get_graph("2026-01-01", relations="issuer_of")
    manifest.write_text('{"current":"v1","generations":[{"vintage":"v1","files":["data/missing.parquet"]}]}')
    with pytest.raises(WorldModelNotAvailable, match=f"{SECURITY_MASTER}.*missing"):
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


@pytest.mark.parametrize("partition", ["data", "price-series"])
def test_security_master_rejects_an_old_shard_in_a_mixed_generation(tmp_path, partition):
    edition = write_master(tmp_path)
    certified = edition / partition / "train.parquet"
    legacy = edition / partition / "train-2025.parquet"
    pq.write_table(pq.read_table(certified).replace_schema_metadata(None), legacy)
    with pytest.raises(WorldModelNotAvailable, match="train-2025.parquet.*boundary format"):
        security_master("2026-01-01", price_series=partition == "price-series", local_dir=tmp_path)


def test_reused_ticker_is_never_projected_before_the_reassignment_is_known(tmp_path):
    edition = write_master(tmp_path)
    path = edition / "data" / "train.parquet"
    template = pq.read_table(path).to_pylist()[0]
    changed = datetime(2025, 6, 3, 16, tzinfo=timezone.utc)
    effective = date(2025, 4, 1)
    old = {**template, "ticker": "REUSED", "valid_to": None}
    previous = tmp_path / "previous"
    (previous / "data").mkdir(parents=True)
    write_shard([old], previous / "data" / "train.parquet")
    successor = {**old, "entity_id": "successor", "cik": "0001234567", "security_entity_id": "class-new",
                 "share_class_figi": "FIGI-NEW", "valid_from": effective, "known_at": changed}
    write_shard([{**old, "valid_to": effective, "known_at": changed}, successor], path)

    before = "2025-06-03T15:59:59Z"
    after = "2025-06-03T16:00:00Z"
    archived = WorldModel(tables={SECURITY_MASTER: previous})
    current = WorldModel(local_dir=tmp_path)
    stale_link = archived.get_graph(before, "issuer_of", date="2025-04-02")
    assert stale_link[["src", "dst"]].values.tolist() == [["company", "class-a"]]
    assert stale_link.valid_to.isna().all()
    assert current.security_master(before).empty
    assert current.get_graph(before, "issuer_of", date="2025-04-02").empty
    final = current.get_graph(after, "issuer_of", date="2025-04-02")
    assert final[["src", "dst"]].values.tolist() == [["successor", "class-new"]]


def test_hub_private_404_does_not_read_on_without_security_master(monkeypatch, tmp_path):
    from huggingface_hub.errors import RepositoryNotFoundError
    from pwb.world_model._source import HubSource

    class PrivateRepositoryHidden(RepositoryNotFoundError):
        def __init__(self):
            Exception.__init__(self, "repository unavailable")
            self.response = SimpleNamespace(status_code=404)

    def hidden(*args, **kwargs):
        try:
            raise PrivateRepositoryHidden()
        except RepositoryNotFoundError as cause:
            raise RuntimeError("snapshot failed") from cause

    stored_edge(tmp_path, "SupplyChain", "customer_of", "customer")
    model = WorldModel(local_dir=tmp_path)
    monkeypatch.setattr("pwb.datasets._hub_snapshot", hidden)
    local_files = model.source.files
    hub = HubSource(token="fixture-token")

    def files(table, *args, **kwargs):
        if table == SECURITY_MASTER:
            return hub.files(table, *args, **kwargs)
        return local_files(table, *args, **kwargs)

    monkeypatch.setattr(model.source, "files", files)
    with pytest.raises(WorldModelNotAvailable, match="404.*private") as raised:
        model.get_graph("2026-01-01", ["issuer_of", "customer_of"])
    assert not isinstance(raised.value, WorldModelUnpublished)


def test_an_interval_reads_open_until_its_end_was_public(tmp_path):
    # v2 generations publish a closed interval twice: open from its start's
    # proof, closed from its end's. The reader keeps the latest version known.
    edition = tmp_path / SECURITY_MASTER / "20261208T000000Z"
    (edition / "data").mkdir(parents=True)
    (edition / "manifest.json").write_text('{"kind": "linked"}')
    utc = lambda text: datetime.fromisoformat(text).replace(tzinfo=timezone.utc)  # noqa: E731
    base = {"entity_id": "issuer", "security_entity_id": "class", "share_class_figi": "FIGI", "ticker": "EQR",
            "cik": "0000906107", "composite_figi": "COMPOSITE", "cusip": None, "valid_from": date(2017, 5, 4)}
    write_shard([dict(base, valid_to=None, known_at=utc("2017-05-04T20:21:59")),
                 dict(base, valid_to=date(2026, 8, 18), known_at=utc("2026-08-18T00:00:00"))],
                edition / "data" / "train.parquet")
    before = security_master("2020-01-02", local_dir=tmp_path)
    assert len(before) == 1 and pd.isna(before.iloc[0]["valid_to"])
    after = security_master("2026-09-01", local_dir=tmp_path)
    assert len(after) == 1 and str(pd.Timestamp(after.iloc[0]["valid_to"]).date()) == "2026-08-18"
    assert security_master("2017-05-03", local_dir=tmp_path).empty


def _cover_identifiers(root, source="sec_xbrl_notes:0000000000-24-000001"):
    # The producer keeps a ticker read on a filing cover valid 180 days after
    # the last filing showing it: here past the 2025-03-01 rename.
    from test_world_model import IDENTIFIERS_SCHEMA, ident, write_table

    write_table(root / "WorldModel-Identifiers",
                [ident("company", "EQR", "2024-01-01", "2025-08-28", "2024-03-01", source=source)],
                IDENTIFIERS_SCHEMA)


def test_filing_cover_ticker_end_is_bounded_by_the_security_master(tmp_path):
    _cover_identifiers(tmp_path)
    write_master(tmp_path)
    model = WorldModel(local_dir=tmp_path)
    # After the rename the SecurityMaster ends EQR: the projected cover interval no longer resolves.
    assert model.resolve("EQR", "2025-04-01") is None
    assert model.resolve("EQR", "2025-08-27") is None
    found = model.resolve("EQR", "2025-02-03", details=True)
    assert found["entity_id"] == "company"
    assert (found["valid_from"], found["valid_to"]) == (date(2024, 1, 1), date(2025, 3, 1))
    panel = model.resolve_panel(["EQR"], ["2025-02-03", "2025-04-01"], details=True)
    assert panel["entity_id"].isna().tolist() == [False, True]
    assert panel["valid_to"].iloc[0] == pd.Timestamp("2025-03-01")


def test_other_ticker_sources_and_a_missing_security_master_keep_the_identifiers_interval(tmp_path):
    _cover_identifiers(tmp_path / "listed", source="catalogue_cik_snapshot")
    write_master(tmp_path / "listed")
    assert WorldModel(local_dir=tmp_path / "listed").resolve("EQR", "2025-04-01") == "company"
    _cover_identifiers(tmp_path / "alone")
    alone = WorldModel(local_dir=tmp_path / "alone").resolve("EQR", "2025-04-01", details=True)
    assert (alone["entity_id"], alone["valid_to"]) == ("company", date(2025, 8, 28))
