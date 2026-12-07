"""Public graph routing, using the technology parity rule accepted in C116."""

import json
from hashlib import sha256
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from test_world_model import EDGES_SCHEMA, edge, write_table

from pwb.world_model import WorldModel, technology_kernel
from pwb.world_model.technology_kernel import METHOD, PATENT_COLUMNS


def test_technology_cutover_requires_parity_and_respects_dated_identity(tmp_path):
    archive = tmp_path / "WorldModel-Edges-Technology"
    write_table(archive, [edge("A", "B", "tech_similar", "2016-01-01", "2021-01-01",
                              "2020-06-02", method=METHOD, weight=1.0)], EDGES_SCHEMA)
    target = tmp_path / "Stocks-Daily-Patents"
    target.mkdir()
    frame = pd.DataFrame([
        {
            "record_id": f"{issuer}{number}", "known_at": pd.Timestamp(known),
            "vintage": "2021-01-01", "patent_type": "utility", "entity_id": issuer,
            "patent_id": f"{issuer}{number}", "grant_date": pd.Timestamp("2020-06-01"),
            "link_confidence": 0.9, "link_known_at": pd.Timestamp(known),
            "cpc_at_issue": ["G06F"], "cpc_current": ["A01B"],
        }
        for issuer, known in (("A", "2020-06-02T03:59:59Z"), ("B", "2020-12-10T12:00:00Z"))
        for number in range(5)
    ], columns=PATENT_COLUMNS)
    pq.write_table(pa.Table.from_pandas(frame), target / "train-2020.parquet")
    receipt = target / "manifest.json"
    manifest = {"source_revision": "patentsview:2026-03-12", "reference_generation": "pinned-reference",
                "built_at": "2021-01-01T04:59:59Z"}
    proof = {
        **manifest,
        "archive_revision": "32dbb4f661ae12a127885bdec6deb47f594e9de8",
        "catalogue_built_at": manifest["built_at"],
        "expected_rows": 1, "matched_rows": 1, "earlier_known_at": 1,
        "max_abs_weight_difference": 0.0, "last_complete_window": 2020,
    }
    receipt.write_text(json.dumps({**manifest, "technology_parity": proof}))
    call = WorldModel(local_dir=tmp_path).get_graph
    assert len(call("2020-12-01", relations="tech_similar", families=["Technology"])) == 1

    proof["earlier_known_at"] = 0
    receipt.write_text(json.dumps({**manifest, "technology_parity": proof}))
    assert call("2020-12-01", relations="tech_similar", families=["Technology"]).empty
    result = call("2020-12-11", relations="tech_similar", families=["Technology"])
    assert result[["src", "dst"]].values.tolist() == [["A", "B"]]
    assert result["known_at"].iloc[0] == pd.Timestamp("2020-12-10T12:00:00Z")
    assert result["weight"].iloc[0] == 1.0

def test_technology_kernel_matches_producer_copy_seal():
    raw = Path(technology_kernel.__file__).read_bytes()
    assert sha256(raw).hexdigest() == "2d4c757fb85bf52a24b00ba8c46c7f0f80faa46d3c6e0c491ebc104bbadef2bd"
