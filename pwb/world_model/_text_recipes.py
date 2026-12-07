"""WM5 term counts and point-in-time business-section similarities."""


import pandas as pd
from .c105_text_kernel import (
    ACCESSION as ACCESSION,
    Hasher as Hasher,
    Loader as Loader,
    MAX_DF as MAX_DF,
    MIN_PREVIOUS_FILERS as MIN_PREVIOUS_FILERS,
    N_FEATURES as N_FEATURES,
    PEER_SECTION as PEER_SECTION,
    PEER_WINDOW_DAYS as PEER_WINDOW_DAYS,
    SECTIONS as SECTIONS,
    STOP_WORDS as STOP_WORDS,
    TOKEN as TOKEN,
    TOP_K as TOP_K,
    accession as accession,
    column as column,
    filings as filings,
    idf as idf,
    known_at as known_at,
    murmurhash3_32 as murmurhash3_32,
    text_peers as text_peers,
    weigh as weigh,
    year_features as year_features,
)

SOURCE = "Stocks-Yearly-Sections10K"


METHOD_SIMILAR = "tfidf_v1:business:hash2^20:idf_prev_year:maxdf0.25:top50"


def recipe(load_sections, years, cutoff, resolve_panel):
    """Compute business-section peers on the filings visible at a point in time."""
    hasher = Hasher()
    publications = {}

    def load(year):
        frame = load_sections(year)
        if frame.empty:
            return None, None
        frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
        frame = frame.dropna(subset=["cik", "date", "text", "filing_url"]).copy()
        frame["accession"] = frame["filing_url"].map(accession)
        acceptance = {}
        if "acceptance_datetime" in frame:
            indexed = frame.dropna(subset=["acceptance_datetime"])
            dated = pd.to_datetime(indexed["acceptance_datetime"], utc=True, errors="coerce")
            acceptance = dict(zip(indexed["accession"], dated))
        frame["filing_known_at"] = known_at(frame["accession"], frame["date"], acceptance)
        frame = frame[frame["filing_known_at"] <= cutoff].dropna(subset=["accession"])
        if frame.empty:
            return None, None
        meta, counts = year_features(frame, hasher)
        meta["filing_known_at"] = known_at(meta["accession"], meta["date"], acceptance)
        publications.update(zip(meta["accession"], meta["filing_known_at"]))
        return meta, counts

    peers = text_peers(load, years, filing_times=True)
    if peers.empty:
        return pd.DataFrame()
    query = resolve_panel(peers["cik"], peers["date"], scheme="cik", pairs=True, as_of=cutoff, details=True)
    peer = resolve_panel(peers["cik_peer"], peers["date_peer"], scheme="cik", pairs=True, as_of=cutoff, details=True)
    peers["left"] = query["entity_id"].to_numpy()
    peers["right"] = peer["entity_id"].to_numpy()
    times = pd.concat([peers["accession"].map(publications).reset_index(drop=True),
                       peers["accession_peer"].map(publications).reset_index(drop=True),
                       query["known_at"], peer["known_at"]], axis=1)
    peers["known_at"] = pd.to_datetime(times.max(axis=1), utc=True).to_numpy()
    peers = peers.dropna(subset=["left", "right"])
    peers = peers[(peers["left"] != peers["right"]) & (peers["known_at"] <= cutoff)]
    swap = peers["left"] > peers["right"]
    return pd.DataFrame({
        "src": peers["left"].where(~swap, peers["right"]), "dst": peers["right"].where(~swap, peers["left"]),
        "relation": "text_similar", "weight": peers["weight"].clip(0, 1), "sign": None,
        "valid_from": peers["date"], "valid_to": None, "known_at": peers["known_at"],
        "source": SOURCE, "source_doc": peers["accession"], "confidence": 1.0, "method": METHOD_SIMILAR,
        "evidence": None, "rank": peers["rank"],
    }).sort_values("rank", kind="stable").drop_duplicates(["src", "dst", "known_at"]).drop(columns="rank")
