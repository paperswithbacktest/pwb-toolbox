"""Public-reader regression tests for the linked SecurityMaster projection."""

from datetime import date, datetime, timezone

import pyarrow as pa
import pyarrow.parquet as pq

from pwb.world_model.reader import WorldModel


def write_master(root):
    table = root / "WorldModel-SecurityMaster"
    edition = table / "20261206T222000Z"
    (edition / "data").mkdir(parents=True)
    (edition / "manifest.json").write_text('{"kind": "linked"}')
    dates = date.fromisoformat

    def row(issuer, security, figi, start, end, know):
        return {
            "entity_id": issuer, "security_entity_id": security, "share_class_figi": figi,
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
    pq.write_table(pa.table({"series_symbol": ["OLD", "NEW"]}),
                   edition / "price-series" / "train.parquet")


def test_issuer_of_uses_known_and_valid_dates_without_collapsing_distinct_intervals(tmp_path):
    write_master(tmp_path)
    model = WorldModel(local_dir=tmp_path)
    assert model.get_graph("2023-12-31", relations="issuer_of").empty
    early = model.get_graph("2024-01-02", relations="issuer_of")
    assert list(zip(early.src, early.dst)) == [("company", "class-a")]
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
