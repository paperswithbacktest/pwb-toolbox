"""Issuer edges derived from the dated share classes in SecurityMaster."""

from collections import defaultdict

import pandas as pd

from . import _pit

SECURITY_MASTER = "WorldModel-SecurityMaster"
ISSUER_METHOD = "reference:v0.2"
BOUNDARY_SCHEMA_METADATA = {b"pwb.security_master.known_at": b"max_boundary_evidence_v1"}
CLASS_COLUMNS = [
    "entity_id", "security_entity_id", "share_class_figi", "valid_from", "valid_to", "known_at",
]


def issuer_edges(master: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Return all unambiguous half-open intervals visible to the caller."""
    visible = _pit.typed(master)
    visible = visible[visible["known_at"].le(cutoff) & visible["share_class_figi"].notna()]
    edges = []
    for security, rows in visible.groupby("security_entity_id", sort=True):
        records = list(rows.itertuples(index=False))
        starts = defaultdict(list)
        stops = defaultdict(list)
        for index, row in enumerate(records):
            starts[row.valid_from].append(index)
            if pd.notna(row.valid_to):
                stops[row.valid_to].append(index)
        boundaries = sorted(starts.keys() | stops.keys())
        active = set()
        for index, start in enumerate(boundaries):
            active.difference_update(stops[start])
            active.update(starts[start])
            issuers = {records[key].entity_id for key in active}
            if len(issuers) != 1:
                continue
            end = boundaries[index + 1] if index + 1 < len(boundaries) else None
            boundary_rows = starts[start] + stops[start]
            if end is not None:
                boundary_rows = boundary_rows + starts[end] + stops[end]
            first_proof = min(records[key].known_at for key in active)
            known_at = max([first_proof, *(records[key].known_at for key in boundary_rows)])
            figis = {records[key].share_class_figi for key in active}
            if len(figis) != 1:
                raise ValueError(f"Different share-class FIGIs for {security!r}")
            figi, = figis
            issuer, = issuers
            previous = edges[-1] if edges else None
            if (previous is not None and (previous["src"], previous["dst"]) == (issuer, security)
                    and previous["valid_to"] == start):
                previous["valid_to"] = end
                previous["known_at"] = max(previous["known_at"], known_at)
                continue
            edges.append({
                "src": issuer, "dst": security, "relation": "issuer_of", "weight": 1.0, "sign": None,
                "valid_from": start, "valid_to": end, "known_at": known_at, "source": SECURITY_MASTER,
                "source_doc": figi, "confidence": 1.0, "method": ISSUER_METHOD,
                "evidence": f"Share-class FIGI {figi}.",
            })
    return _pit.typed(pd.DataFrame.from_records(edges))
