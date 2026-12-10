"""Pure WM6 recipe. The producer and reader keep byte-identical copies."""

from collections.abc import Iterable
from datetime import date, datetime

import numpy as np
import pandas as pd

SOURCE = "USPTO PatentsView"
WINDOW_YEARS = 5
MIN_PATENTS = 5
TOP_K = 50
COSINE_TIE_ATOL = 1e-12
METHOD = "cpc_subclass_v1:at_issue_else_current:5y:min5:top50"
PATENT_COLUMNS = (
    "record_id", "known_at", "vintage", "patent_type", "entity_id", "patent_id", "grant_date",
    "link_confidence", "link_known_at", "cpc_at_issue", "cpc_current",
)
EDGE_COLUMNS = (
    "src", "dst", "relation", "weight", "sign", "valid_from", "valid_to", "known_at",
    "source", "source_doc", "confidence", "method", "evidence",
)


def date_only_known_at(days: pd.Series) -> pd.Series:
    return (pd.to_datetime(days) + pd.Timedelta(hours=23, minutes=59, seconds=59)).dt.tz_localize(
        "America/New_York").dt.tz_convert("UTC")


def edge_known_at(last_grant: pd.Series, name_known_at: pd.Series) -> pd.Series:
    """The later of the window's last grant (23:59:59 New York) and the matched names' ``name_known_at``."""
    grant = date_only_known_at(last_grant)
    named = pd.to_datetime(name_known_at, utc=True)
    return pd.Series(np.where(named.notna() & (named > grant), named, grant), index=last_grant.index).pipe(
        pd.to_datetime, utc=True)


def patent_classes(cpc_at_issue: pd.DataFrame | None, cpc_current: pd.DataFrame) -> pd.DataFrame:
    """``patent_id``, ``subclass``, ``share`` (1 / number of subclasses of the patent), ``at_issue``."""
    cur = cpc_current[["patent_id", "cpc_subclass"]].dropna().drop_duplicates()
    if cpc_at_issue is not None and len(cpc_at_issue):
        iss = cpc_at_issue[["patent_id", "cpc_subclass"]].dropna().drop_duplicates()
        cur = cur[~cur["patent_id"].isin(set(iss["patent_id"]))]
        both = pd.concat([iss.assign(at_issue=True), cur.assign(at_issue=False)], ignore_index=True)
    else:
        both = cur.assign(at_issue=False)
    both = both.rename(columns={"cpc_subclass": "subclass"})
    both["share"] = 1.0 / both.groupby("patent_id")["subclass"].transform("size")
    return both


def _rank_peers(scores, entities, k):
    """Return the ranked top k and, if split by k, the positive cutoff group."""
    ordered = np.argsort(-scores, kind="stable")
    weights = np.clip(scores, 0, 1).astype(np.float32)
    start = 0
    while start < k:
        leader = ordered[start]
        group_end = start + 1
        while group_end < len(ordered):
            peer = ordered[group_end]
            if weights[peer] != weights[leader] or scores[leader] - scores[peer] > COSINE_TIE_ATOL:
                break
            group_end += 1
        if group_end - start > 1:
            equal = ordered[start:group_end]
            ordered[start:group_end] = equal[np.argsort(entities[equal], kind="stable")]
        if group_end > k and scores[leader] > 0:
            return ordered[:k], ordered[start:group_end], float(scores[leader])
        start = group_end
    return ordered[:k], (), None


def tech_peers(fp: pd.DataFrame, classes: pd.DataFrame, years: Iterable[int], *, top_k: int = TOP_K,
               min_patents: int = MIN_PATENTS, boundary=None) -> pd.DataFrame:
    """For each window ending in ``year``, each company's nearest companies by cosine of CPC vectors.

    ``name_known_at`` of a pair: the latest ``name_known_at`` among the window's patents of either company
    (a vector is only known once every name it was matched on was public)."""
    fp = fp.assign(year=pd.to_datetime(fp["patent_date"]).dt.year,
                   name_known_at=pd.to_datetime(fp["name_known_at"], utc=True))
    subclasses = {s: i for i, s in enumerate(sorted(classes["subclass"].unique()))}
    cls = classes.assign(col=classes["subclass"].map(subclasses))[["patent_id", "col", "share"]]
    out = []
    for year in years:
        w = fp[(fp["year"] > year - WINDOW_YEARS) & (fp["year"] <= year)]
        counts = w.groupby("entity_id")["patent_id"].nunique()
        keep = counts[counts >= min_patents].index
        w = w[w["entity_id"].isin(keep)]
        if w["entity_id"].nunique() < 2:
            continue
        v = w[["patent_id", "entity_id"]].merge(cls, on="patent_id").groupby(["entity_id", "col"])["share"].sum()
        firms = v.index.get_level_values(0).unique()
        row = pd.Index(firms).get_indexer(v.index.get_level_values(0))
        M = np.zeros((len(firms), len(subclasses)), np.float64)
        M[row, v.index.get_level_values(1).to_numpy()] = v.to_numpy()
        # numpy on Apple's Accelerate raises spurious floating-point warnings here; the result is checked
        with np.errstate(all="ignore"):
            norms = np.sqrt((M * M).sum(axis=1))
            norms[norms == 0] = 1.0
            M /= norms[:, None]
            S = M @ M.T
        if not np.isfinite(S).all():
            raise ValueError(f"non-finite cosine in the window ending {year}")
        np.fill_diagonal(S, -1.0)
        k = min(top_k, len(firms) - 1)
        conf = w.groupby("entity_id")["confidence"].min().reindex(firms)
        named = w.groupby("entity_id")["name_known_at"].max().reindex(firms).to_numpy()
        f = np.asarray(firms)
        last_grant = w["patent_date"].max()
        idx = np.empty((len(f), k), dtype=np.intp)
        grant_known = date_only_known_at(pd.Series([last_grant])).iat[0] if boundary is not None else None
        for origin, scores in enumerate(S):
            selected, tied, anchor = _rank_peers(scores, f, k)
            idx[origin] = selected
            if boundary is not None and anchor is not None:
                chosen = set(selected)
                boundary(year, f[origin], {
                    f[peer]: (float(scores[peer]), anchor, peer in chosen, max(grant_known, named[origin], named[peer]))
                    for peer in tied
                })
        vals = np.take_along_axis(S, idx, axis=1)
        qi = np.repeat(np.arange(len(firms)), k)
        ok = vals.ravel() > 0
        q, p = qi[ok], idx.ravel()[ok]
        out.append(pd.DataFrame({
            "entity": f[q], "peer": f[p], "weight": vals.ravel()[ok].astype(np.float32),
            "rank": np.tile(np.arange(1, k + 1), len(firms))[ok], "year": year,
            # the ranking reads every company of the window: the window is known at its last grant
            "last_grant": last_grant,
            # ... and a pair only once the names that tie its patents to both companies were public
            "name_known_at": np.maximum(named[q], named[p]),
            "confidence": np.minimum(conf.to_numpy()[q], conf.to_numpy()[p]),
            "patents": counts.reindex(firms).to_numpy()[q],
        }))
    cols = ["entity", "peer", "weight", "rank", "year", "last_grant", "name_known_at", "confidence", "patents"]
    return pd.concat(out, ignore_index=True)[cols] if out else pd.DataFrame(columns=cols)


def edge_frame(peers: pd.DataFrame, *, vintage: str, run_at: datetime) -> tuple[pd.DataFrame, dict]:
    """Contract table (DESIGN.md §3.4) and its counts."""
    p = peers[peers["entity"] != peers["peer"]]
    lo = np.where(p["entity"] < p["peer"], p["entity"], p["peer"])
    hi = np.where(p["entity"] < p["peer"], p["peer"], p["entity"])
    frame = pd.DataFrame({
        "src": lo, "dst": hi, "relation": "tech_similar",
        "weight": p["weight"].clip(0, 1).astype("float32").to_numpy(), "sign": None,
        "valid_from": [date(int(y) - WINDOW_YEARS + 1, 1, 1) for y in p["year"]],
        "valid_to": [date(int(y) + 1, 1, 1) for y in p["year"]],
        "known_at": edge_known_at(p["last_grant"], p["name_known_at"]).to_numpy(), "source": SOURCE,
        "source_doc": [f"patentsview:{vintage}:grants:{int(y) - WINDOW_YEARS + 1}-{int(y)}" for y in p["year"]],
        "confidence": p["confidence"].astype("float32").to_numpy(), "method": METHOD, "evidence": None,
        "rank": p["rank"].to_numpy(),
    })
    frame = frame.sort_values("rank", kind="stable").drop_duplicates(["src", "dst", "valid_from"])
    frame = frame.drop(columns=["rank"])
    frame["known_at"] = pd.to_datetime(frame["known_at"], utc=True)
    future = int((frame["known_at"] > pd.Timestamp(run_at)).sum())
    frame = frame[frame["known_at"] <= pd.Timestamp(run_at)]
    frame = frame.sort_values(["known_at", "src", "dst"], kind="stable").reset_index(drop=True)
    return frame[list(EDGE_COLUMNS)], {"tech_similar": len(frame), "future_known_at": future}


def technology_frame(frame: pd.DataFrame, years, *, source_vintage, as_of, top_k=None, min_patents=None, boundary=None):
    """Rebuild WM6 edges from linked versions known at the cutoff.

    The annual window's half-open endpoints are fixed by the method. Its
    observation time still requires the latest grant and identity proof used
    by the legacy recipe, so a later revision never changes an earlier read.
    """
    cutoff = pd.Timestamp(as_of)
    if cutoff.tzinfo is None:
        raise ValueError("The technology cutoff must include a timezone")
    typed = frame.loc[frame["known_at"] <= cutoff].sort_values(["known_at", "vintage"], kind="stable")
    typed = typed.drop_duplicates("record_id", keep="last")
    typed = typed[typed["patent_type"] == "utility"]
    facts = typed[typed["entity_id"].notna()].drop_duplicates(["patent_id", "entity_id"])
    if not len(facts):
        return pd.DataFrame(columns=EDGE_COLUMNS), {"tech_similar": 0, "future_known_at": 0}
    patent_classes_input = facts.drop_duplicates("patent_id")
    at_issue = patent_classes_input[["patent_id", "cpc_at_issue"]].explode("cpc_at_issue")
    current = patent_classes_input[["patent_id", "cpc_current"]].explode("cpc_current")
    classes = patent_classes(at_issue.rename(columns={"cpc_at_issue": "cpc_subclass"}),
                             current.rename(columns={"cpc_current": "cpc_subclass"}))
    firms = facts.rename(columns={"grant_date": "patent_date", "link_confidence": "confidence",
                                 "link_known_at": "name_known_at"}).copy()
    firms["patent_date"] = pd.to_datetime(firms["patent_date"])
    peers = tech_peers(firms, classes, years, top_k=TOP_K if top_k is None else top_k,
                      min_patents=MIN_PATENTS if min_patents is None else min_patents, boundary=boundary)
    if peers.empty:
        return pd.DataFrame(columns=EDGE_COLUMNS), {"tech_similar": 0, "future_known_at": 0}
    return edge_frame(peers, vintage=source_vintage, run_at=cutoff)
