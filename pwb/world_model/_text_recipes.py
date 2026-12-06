"""WM5 term counts and point-in-time business-section similarities."""

from collections import Counter
from datetime import datetime
import re
from typing import Callable, Iterable, Mapping

import numpy as np
import pandas as pd
import scipy.sparse as sp

SOURCE = "Stocks-Yearly-Sections10K"


SECTIONS = ("business", "risk_factors")


PEER_SECTION = "business"


N_FEATURES = 2 ** 20


TOP_K = 50


MAX_DF = 0.25


PEER_WINDOW_DAYS = 365


MIN_PREVIOUS_FILERS = 100


METHOD_SIMILAR = "tfidf_v1:business:hash2^20:idf_prev_year:maxdf0.25:top50"


TOKEN = re.compile(r"(?u)\b[a-z]{3,}\b")


ACCESSION = re.compile(r"/(\d{10})-?(\d{2})-?(\d{6})")


_M32 = 0xFFFFFFFF


STOP_WORDS = frozenset("""
a about above across after afterwards again against all almost alone along already also although always am
among amongst amoungst amount an and another any anyhow anyone anything anyway anywhere are around as at
back be became because become becomes becoming been before beforehand behind being below beside besides
between beyond bill both bottom but by call can cannot cant co con could couldnt cry de describe detail do
done down due during each eg eight either eleven else elsewhere empty enough etc even ever every everyone
everything everywhere except few fifteen fifty fill find fire first five for former formerly forty found
four from front full further get give go had has hasnt have he hence her here hereafter hereby herein
hereupon hers herself him himself his how however hundred i ie if in inc indeed interest into is it its
itself keep last latter latterly least less ltd made many may me meanwhile might mill mine more moreover
most mostly move much must my myself name namely neither never nevertheless next nine no nobody none noone
nor not nothing now nowhere of off often on once one only onto or other others otherwise our ours
ourselves out over own part per perhaps please put rather re same see seem seemed seeming seems serious
several she should show side since sincere six sixty so some somehow someone something sometime sometimes
somewhere still such system take ten than that the their them themselves then thence there thereafter
thereby therefore therein thereupon these they thick thin third this those though three through
throughout thru thus to together too top toward towards twelve twenty two un under until up upon us very
via was we well were what whatever when whence whenever where whereafter whereas whereby wherein
whereupon wherever whether which while whither who whoever whole whom whose why will with within without
would yet you your yours yourself yourselves
""".split())


def murmurhash3_32(key: bytes, seed: int = 0) -> int:
    """Signed 32-bit MurmurHash3 (x86), as ``sklearn.utils.murmurhash3_32(key, seed, positive=False)``."""
    c1, c2 = 0xCC9E2D51, 0x1B873593
    h = seed & _M32
    n = len(key) // 4 * 4
    for i in range(0, n, 4):
        k = (int.from_bytes(key[i:i + 4], "little") * c1) & _M32
        k = (((k << 15) | (k >> 17)) & _M32) * c2 & _M32
        h ^= k
        h = ((h << 13) | (h >> 19)) & _M32
        h = (h * 5 + 0xE6546B64) & _M32
    tail, k = key[n:], 0
    if len(tail) == 3:
        k ^= tail[2] << 16
    if len(tail) >= 2:
        k ^= tail[1] << 8
    if tail:
        k ^= tail[0]
        k = (k * c1) & _M32
        k = (((k << 15) | (k >> 17)) & _M32) * c2 & _M32
        h ^= k
    h ^= len(key)
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & _M32
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & _M32
    h ^= h >> 16
    return h - (1 << 32) if h & 0x80000000 else h


def column(token: str, n_features: int = N_FEATURES) -> int:
    h = murmurhash3_32(token.encode("utf-8"))
    if h == -(1 << 31):
        return (2 ** 31 - 1 - (n_features - 1)) % n_features
    return abs(h) % n_features


class Hasher:
    """Token -> hashed column, with a cache (10-K vocabularies repeat a few hundred thousand words)."""

    def __init__(self, n_features: int = N_FEATURES):
        self.n_features = n_features
        self._columns: dict[str, int] = {}

    def counts(self, texts: Iterable[str]) -> sp.csr_matrix:
        indptr, indices, values = [0], [], []
        cache = self._columns
        for text in texts:
            row: dict[int, float] = {}
            for token, n in Counter(TOKEN.findall((text or "").lower())).items():
                if token in STOP_WORDS:
                    continue
                j = cache.get(token)
                if j is None:
                    j = cache[token] = column(token, self.n_features)
                row[j] = row.get(j, 0.0) + n
            indices.extend(row)
            values.extend(row.values())
            indptr.append(len(indices))
        X = sp.csr_matrix((np.asarray(values, np.float32), np.asarray(indices, np.int32),
                           np.asarray(indptr, np.int64)), shape=(len(indptr) - 1, self.n_features))
        X.sort_indices()
        return X


def accession(url: str | None) -> str | None:
    match = ACCESSION.search(url or "")
    return "-".join(match.groups()) if match else None


def filings(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per (cik, section, filing date): the longest text (a re-parsed duplicate otherwise)."""
    f = frame[frame["section"].isin(SECTIONS)].copy()
    f["cik"] = f["cik"].astype(str).str.zfill(10)
    f["date"] = pd.to_datetime(f["date"]).dt.normalize()
    f["accession"] = f["filing_url"].map(accession)
    f["nchar"] = f["text"].fillna("").str.len()
    f = f.sort_values("nchar", ascending=False, kind="stable").drop_duplicates(["cik", "section", "date"])
    return f.sort_values(["section", "cik", "date"], kind="stable").reset_index(drop=True)


def year_features(frame: pd.DataFrame, hasher: Hasher | None = None) -> tuple[pd.DataFrame, sp.csr_matrix]:
    """Filing metadata (no text) and its hashed term counts, row for row."""
    f = filings(frame)
    X = (hasher or Hasher()).counts(f["text"].tolist())
    meta = f[["cik", "symbol", "date", "section", "accession"]].reset_index(drop=True)
    meta["ntok"] = np.asarray(X.sum(axis=1)).ravel().astype("int64")
    return meta, X


def idf(X: sp.csr_matrix, max_df: float | None = None) -> np.ndarray:
    n = X.shape[0]
    df = np.bincount(X.indices, minlength=X.shape[1]).astype(np.float64)
    out = (np.log((1.0 + n) / (1.0 + df)) + 1.0).astype(np.float32)
    if max_df is not None:
        out[df / max(n, 1) > max_df] = 0.0
    return out


def weigh(X: sp.csr_matrix, weights: np.ndarray) -> sp.csr_matrix:
    Y = X.copy().astype(np.float32)
    Y.data = (1.0 + np.log(Y.data)).astype(np.float32)
    Y = (Y @ sp.diags(weights)).tocsr()
    norms = np.sqrt(np.asarray(Y.multiply(Y).sum(axis=1)).ravel())
    norms[norms == 0] = 1.0
    return (sp.diags((1.0 / norms).astype(np.float32)) @ Y).astype(np.float32).tocsr()


Loader = Callable[[int], "tuple[pd.DataFrame, sp.csr_matrix] | tuple[None, None]"]


def _years(load: Loader, wanted: Iterable[int]):
    cache: dict[int, tuple] = {}

    def get(year):
        if year not in cache:
            cache[year] = load(year)
        return cache[year]

    for year in wanted:
        for stale in [k for k in cache if k < year - 1]:
            del cache[stale]
        yield year, get


def text_peers(load: Loader, years: Iterable[int], *, top_k: int = TOP_K, batch: int = 500) -> pd.DataFrame:
    """Nearest business sections among the 10-Ks known at each filing date (directed, ranked)."""
    out = []
    for year, get in _years(load, years):
        (mq, Xq), (mp, Xp) = get(year), get(year - 1)
        if mq is None or mp is None:
            continue
        bq, bp = (mq["section"] == PEER_SECTION).to_numpy(), (mp["section"] == PEER_SECTION).to_numpy()
        if bp.sum() < MIN_PREVIOUS_FILERS or not bq.any():
            continue
        mq, Xq, mp, Xp = mq[bq].reset_index(drop=True), Xq[bq], mp[bp].reset_index(drop=True), Xp[bp]
        weights = idf(Xp, MAX_DF)
        cand = pd.concat([mp, mq], ignore_index=True)
        C = weigh(sp.vstack([Xp, Xq]).tocsr(), weights)
        Q = weigh(Xq, weights)
        cd = cand["date"].to_numpy().astype("datetime64[D]").astype(np.int64)
        has_times = "filing_known_at" in cand and "filing_known_at" in mq
        available = cand["filing_known_at"].array.asi8 if has_times else cd
        order = cand.assign(available=available).sort_values(["cik", "available", "date"], kind="stable")
        following = order.groupby("cik")["available"].shift(-1, fill_value=np.iinfo(np.int64).max)
        cand_next = np.empty(len(cand), np.int64)
        cand_next[order.index.to_numpy()] = following.to_numpy()
        cik_c = cand["cik"].to_numpy()
        qd = mq["date"].to_numpy().astype("datetime64[D]").astype(np.int64)
        cik_q = mq["cik"].to_numpy()
        CT = C.T.tocsr()
        for s in range(0, Q.shape[0], batch):
            e = min(s + batch, Q.shape[0])
            S = (Q[s:e] @ CT).toarray()
            dq = qd[s:e][:, None]
            observed = mq["filing_known_at"].array.asi8[s:e, None] if has_times else dq
            valid = (
                (cd[None, :] <= dq)
                & (cd[None, :] > dq - PEER_WINDOW_DAYS)
                & (available[None, :] <= observed)
                & (cand_next[None, :] > observed)
                & (cik_c[None, :] != cik_q[s:e, None])
            )
            S[~valid] = -1.0
            k = min(top_k, S.shape[1] - 1)
            if k < 1:
                continue
            idx = np.argpartition(-S, k, axis=1)[:, :k]
            vals = np.take_along_axis(S, idx, axis=1)
            rank_order = np.argsort(-vals, axis=1, kind="stable")
            idx = np.take_along_axis(idx, rank_order, axis=1).ravel()
            vals = np.take_along_axis(vals, rank_order, axis=1).ravel()
            qi = np.repeat(np.arange(s, e), k)
            ok = vals > 0
            qi, idx, vals = qi[ok], idx[ok], vals[ok]
            out.append(pd.DataFrame({
                "cik": cik_q[qi], "date": mq["date"].to_numpy()[qi], "accession": mq["accession"].to_numpy()[qi],
                "cik_peer": cik_c[idx], "date_peer": cand["date"].to_numpy()[idx],
                "accession_peer": cand["accession"].to_numpy()[idx],
                "weight": vals.astype(np.float32), "rank": np.tile(np.arange(1, k + 1), e - s)[ok], "year": year,
            }))
    cols = ["cik", "date", "accession", "cik_peer", "date_peer", "accession_peer", "weight", "rank", "year"]
    return pd.concat(out, ignore_index=True)[cols] if out else pd.DataFrame(columns=cols)


def known_at(accessions: pd.Series, days: pd.Series, acceptances: Mapping[str, datetime]) -> pd.Series:
    """Acceptance datetime by accession number, else the filing day at 23:59:59 New York (UTC)."""
    fallback = (pd.to_datetime(days) + pd.Timedelta(hours=23, minutes=59, seconds=59)).dt.tz_localize(
        "America/New_York").dt.tz_convert("UTC")
    exact = pd.to_datetime(accessions.map(acceptances), utc=True)
    return exact.where(exact.notna(), fallback)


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

    peers = text_peers(load, years)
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
