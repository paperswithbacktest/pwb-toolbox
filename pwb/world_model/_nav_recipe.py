"""WM strategy correlations from monthly NAV returns, using the producer's method."""

from base64 import b32encode
from datetime import date, timedelta
from hashlib import sha256

import numpy as np
import pandas as pd
from .c105_nav_kernel import (
    BLOCK as BLOCK,
    _fmt,
    FLOOR_RETURN as FLOOR_RETURN,
    HEDGE_THRESHOLD as HEDGE_THRESHOLD,
    METHOD_VERSION as METHOD_VERSION,
    MIN_ACTIVE_MONTHS as MIN_ACTIVE_MONTHS,
    MIN_NONZERO_SHARE as MIN_NONZERO_SHARE,
    MIN_PAIR_MONTHS as MIN_PAIR_MONTHS,
    TOP_HEDGES as TOP_HEDGES,
    TOP_K as TOP_K,
    WINDOW_MONTHS as WINDOW_MONTHS,
    common_factor as common_factor,
    eligible as eligible,
    fisher_confidence as fisher_confidence,
    month_end_nav as month_end_nav,
    monthly_returns as monthly_returns,
    pair_corr as pair_corr,
    pairwise_corr_blocks as pairwise_corr_blocks,
    residualize as residualize,
    select_pairs as select_pairs,
    windows as windows,
)

NAV_REPO = "paperswithbacktest/Strategies-NAV"


def nav_input_end(tag: str, cutoff) -> date:
    """Exclusive NAV observation date in New York, bounded by the snapshot tag."""
    reading_day = pd.Timestamp(cutoff).tz_convert("America/New_York").date()
    return min(reading_day, date.fromisoformat(tag) + timedelta(days=1))


def _strategy_entity(slug, tag):
    digest = sha256(f"pwb_strategy:{slug}@nav{tag}".encode("utf-8")).digest()
    return "E" + b32encode(digest).decode("ascii")[:12]


def recipe(frames, tag: str, publication, cutoff, *, top_k: int = TOP_K):
    """Compute disjoint-window residual correlations for the pinned NAV revision."""
    publication = pd.Timestamp(publication)
    if publication.tzinfo is None:
        raise ValueError("The NAV snapshot publication requires a timezone")
    if publication > cutoff:
        return pd.DataFrame()
    end = nav_input_end(tag, cutoff)
    frames = [frame.loc[pd.to_datetime(frame["date"]).dt.date < end] for frame in frames if not frame.empty]
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        return pd.DataFrame()
    nav = month_end_nav(frames)
    month_ends = nav.index.end_time.normalize()
    cutoff_clock = pd.Timedelta(hours=23, minutes=59, seconds=59)
    end_known_at = (month_ends + cutoff_clock).tz_localize("America/New_York")
    closed = (month_ends.date < end) & (end_known_at <= cutoff)
    if not closed.any():
        return pd.DataFrame()
    returns = monthly_returns(nav.loc[closed])
    if returns.empty:
        return pd.DataFrame()
    window_proofs = pd.Series(end_known_at, index=nav.index)
    method = f"{METHOD_VERSION}:nav{tag}:factor=median:w{WINDOW_MONTHS}:k{top_k}:h{TOP_HEDGES}"
    factor = common_factor(returns)
    slugs = np.array(returns.columns)
    ids = np.array([_strategy_entity(slug, tag) for slug in slugs])
    result, previous = [], None
    for first, last in windows(returns.index):
        # The observed end of the window also proves its earlier calendar start.
        known_at = max(publication, window_proofs[last])
        block = returns.loc[first:last]
        cols = eligible(block)
        pos = returns.columns.get_indexer(cols)
        if len(cols) < 2:
            previous = None
            continue
        raw = block[cols].to_numpy(dtype="float64")
        resid = residualize(block[cols], factor).to_numpy(dtype="float64")
        pairs = select_pairs(resid, top_k=top_k)
        i, j = pairs["i"].to_numpy(), pairs["j"].to_numpy()
        gi, gj = pos[i], pos[j]
        raw_r, _ = pair_corr(raw, i, j)
        prev = np.full(len(pairs), np.nan)
        if previous is not None:
            p_pos, p_resid = previous
            where = {g: k for k, g in enumerate(p_pos)}
            pi = np.array([where.get(g, -1) for g in gi], dtype=int)
            pj = np.array([where.get(g, -1) for g in gj], dtype=int)
            ok = (pi >= 0) & (pj >= 0)
            if ok.any():
                prev[ok], _ = pair_corr(p_resid, pi[ok], pj[ok])
        previous = (pos, resid)
        rho, n = pairs["rho"].to_numpy(dtype="float64"), pairs["n"].to_numpy()
        src, dst = ids[gi], ids[gj]
        swap = src > dst
        evidence = [f"n={int(k)} raw={_fmt(a)} resid={_fmt(b)} prev={_fmt(c)}" for k, a, b, c in zip(n, raw_r, rho, prev)]
        result.append(pd.DataFrame({
            "src": np.where(swap, dst, src), "dst": np.where(swap, src, dst), "relation": "nav_corr",
            "weight": rho.astype("float32"), "sign": np.sign(rho).astype("int8"),
            "valid_from": first.start_time.date(), "valid_to": (last + 1).start_time.date(),
            "known_at": known_at, "source": "Strategies-NAV", "source_doc": f"{NAV_REPO}@{tag}",
            "confidence": fisher_confidence(rho, n).astype("float32"), "method": method, "evidence": evidence,
        }))
    return pd.concat(result, ignore_index=True) if result else pd.DataFrame()
