"""WM strategy correlations from monthly NAV returns, using the producer's method."""

from base64 import b32encode
from datetime import date
from hashlib import sha256
import math

import numpy as np
import pandas as pd

NAV_REPO = "paperswithbacktest/Strategies-NAV"


WINDOW_MONTHS = 36


MIN_ACTIVE_MONTHS = 36


MIN_PAIR_MONTHS = 30


MIN_NONZERO_SHARE = 0.5


TOP_K = 10


TOP_HEDGES = 3


HEDGE_THRESHOLD = -0.5


FLOOR_RETURN = -0.99


METHOD_VERSION = "navcorr:v1"


BLOCK = 512  # rows of the correlation matrix computed at once (memory bound: BLOCK x n float32)


def month_end_nav(frames) -> pd.DataFrame:
    """Wide table of month-end NAVs (index: monthly Period, columns: slug) from long ``slug, date, value`` frames."""
    parts = []
    for frame in frames:
        frame = frame[["slug", "date", "value"]].copy()
        frame["date"] = pd.to_datetime(frame["date"])
        frame["month"] = frame["date"].dt.to_period("M")
        parts.append(frame.sort_values(["slug", "date"]).groupby(["slug", "month"], sort=False)["value"].last())
    series = pd.concat(parts)
    series = series[~series.index.duplicated(keep="last")]
    return series.unstack("slug").sort_index()


def monthly_returns(nav: pd.DataFrame, min_active: int = MIN_ACTIVE_MONTHS) -> pd.DataFrame:
    """Monthly returns, flat prefix and suffix cut, NAV sign crossings dropped, short series removed."""
    returns = nav.pct_change(fill_method=None)
    returns = returns.where(returns > FLOOR_RETURN)
    moving = returns.notna() & (returns != 0)
    first = moving.idxmax().where(moving.any())
    last = moving[::-1].idxmax().where(moving.any())
    keep = {}
    for slug in returns.columns:
        if pd.isna(first[slug]):
            continue
        active = returns.loc[first[slug]:last[slug], slug]
        if active.notna().sum() >= min_active:
            keep[slug] = active
    return pd.DataFrame(keep).reindex(returns.index).astype("float64")


def common_factor(returns: pd.DataFrame) -> pd.Series:
    """Cross-sectional median return of the catalogue each month (no look-ahead)."""
    return returns.median(axis=1, skipna=True)


def windows(index: pd.PeriodIndex, months: int = WINDOW_MONTHS) -> list[tuple[pd.Period, pd.Period]]:
    """Disjoint blocks of ``months`` months, anchored on the last month, oldest first."""
    out, end = [], index.max()
    while end - (months - 1) >= index.min():
        out.append((end - (months - 1), end))
        end = end - months
    return out[::-1]


def residualize(block: pd.DataFrame, factor: pd.Series) -> pd.DataFrame:
    """Residuals of each column on ``a + b * factor``, fitted on the column's observed months."""
    y = block.to_numpy(dtype="float64")
    f = factor.reindex(block.index).to_numpy(dtype="float64")[:, None]
    mask = ~np.isnan(y) & ~np.isnan(f)
    n = mask.sum(0)
    fm = np.where(mask, f, 0.0)
    ym = np.where(mask, y, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        f_bar, y_bar = fm.sum(0) / n, ym.sum(0) / n
        fc, yc = np.where(mask, f - f_bar, 0.0), np.where(mask, y - y_bar, 0.0)
        beta = (fc * yc).sum(0) / (fc * fc).sum(0)
    beta = np.nan_to_num(beta)
    resid = np.where(mask, yc - beta * fc, np.nan)
    return pd.DataFrame(resid, index=block.index, columns=block.columns)


def eligible(block: pd.DataFrame) -> pd.Index:
    """Columns with enough months, mostly non-zero, and some variance in the window."""
    observed = block.notna().sum()
    nonzero = (block.fillna(0) != 0).sum()
    std = block.std()
    ok = (observed >= MIN_PAIR_MONTHS) & (nonzero >= MIN_NONZERO_SHARE * observed) & (std > 1e-8)
    return block.columns[ok]


def pairwise_corr_blocks(x: np.ndarray, block: int = BLOCK):
    """Yield ``(start, corr, n)`` row blocks of the pairwise-complete correlation of the columns of ``x``.

    ``x`` is months x strategies with NaNs. Pairwise deletion through masked matrix
    products, in float64 sums over a block of rows at a time.
    """
    # np.errstate: Apple Accelerate raises spurious matmul warnings on finite inputs.
    with np.errstate(all="ignore"):
        yield from _pairwise_corr_blocks(x, block)


def _pairwise_corr_blocks(x: np.ndarray, block: int):
    mask = (~np.isnan(x)).astype("float64")
    x0 = np.nan_to_num(x)
    x2 = x0 * x0
    for start in range(0, x.shape[1], block):
        stop = min(start + block, x.shape[1])
        a, a2, ma = x0[:, start:stop], x2[:, start:stop], mask[:, start:stop]
        n = ma.T @ mask
        sx = a.T @ mask           # sum of x_i over months common with j
        sy = ma.T @ x0            # sum of x_j over months common with i
        sxx = a2.T @ mask
        syy = ma.T @ x2
        sxy = a.T @ x0
        cov = sxy - sx * sy / n
        var = (sxx - sx * sx / n) * (syy - sy * sy / n)
        corr = cov / np.sqrt(var)
        corr[(n < MIN_PAIR_MONTHS) | ~np.isfinite(corr)] = np.nan
        yield start, np.clip(corr, -1.0, 1.0).astype("float32"), n.astype("int16")


def _top(scores: np.ndarray, k: int) -> np.ndarray:
    k = min(k, scores.shape[1])
    if k <= 0:
        return np.empty((scores.shape[0], 0), dtype=int)
    return np.argpartition(-scores, k - 1, axis=1)[:, :k]


def select_pairs(x: np.ndarray, top_k: int = TOP_K, hedges: int = TOP_HEDGES,
                 hedge_threshold: float = HEDGE_THRESHOLD) -> pd.DataFrame:
    """Undirected pairs ``(i < j)``: each column's top-k positive and strongest hedges, with rho and n."""
    keep_i, keep_j, keep_r, keep_n = [], [], [], []
    for start, corr, n in pairwise_corr_blocks(x):
        rows = np.arange(corr.shape[0])
        corr[rows, start + rows] = np.nan  # no self-pair
        ranked = np.where(np.isnan(corr), -np.inf, corr)
        chosen = np.zeros(corr.shape, dtype=bool)
        chosen[rows[:, None], _top(ranked, top_k)] = True
        chosen &= np.isfinite(ranked)
        lowest = np.where(np.isnan(corr), -np.inf, -corr)
        hedge = np.zeros(corr.shape, dtype=bool)
        hedge[rows[:, None], _top(lowest, hedges)] = True
        chosen |= hedge & (np.nan_to_num(corr, nan=0.0) <= hedge_threshold)
        i, j = np.nonzero(chosen)
        keep_i.append(start + i)
        keep_j.append(j)
        keep_r.append(corr[i, j])
        keep_n.append(n[i, j])
    pairs = pd.DataFrame({
        "i": np.concatenate(keep_i), "j": np.concatenate(keep_j),
        "rho": np.concatenate(keep_r), "n": np.concatenate(keep_n),
    })
    lo, hi = np.minimum(pairs["i"], pairs["j"]), np.maximum(pairs["i"], pairs["j"])
    pairs["i"], pairs["j"] = lo, hi
    return pairs.drop_duplicates(["i", "j"]).reset_index(drop=True)


def pair_corr(x: np.ndarray, i: np.ndarray, j: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pairwise-complete correlation and month count for the listed column pairs."""
    a, b = x[:, i], x[:, j]
    m = ~np.isnan(a) & ~np.isnan(b)
    n = m.sum(0)
    a, b = np.where(m, a, 0.0), np.where(m, b, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        am, bm = a.sum(0) / n, b.sum(0) / n
        ac, bc = np.where(m, a - am, 0.0), np.where(m, b - bm, 0.0)
        r = (ac * bc).sum(0) / np.sqrt((ac * ac).sum(0) * (bc * bc).sum(0))
    r[(n < MIN_PAIR_MONTHS) | ~np.isfinite(r)] = np.nan
    return r, n


def fisher_confidence(rho: np.ndarray, n: np.ndarray) -> np.ndarray:
    """1 - two-sided p-value of rho = 0 (Fisher z, normal approximation)."""
    z = np.arctanh(np.clip(rho, -0.999999, 0.999999)) * np.sqrt(np.maximum(n - 3, 1))
    p = np.array([math.erfc(abs(v) / math.sqrt(2)) for v in z])
    return np.clip(1 - p, 0, 1)


def _fmt(v) -> str:
    return "na" if v is None or not np.isfinite(v) else f"{v:.2f}"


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
    tag_day = date.fromisoformat(tag)
    frames = [frame.loc[pd.to_datetime(frame["date"]).dt.date <= tag_day] for frame in frames if not frame.empty]
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        return pd.DataFrame()
    nav = month_end_nav(frames)
    month_ends = nav.index.end_time.normalize()
    cutoff_clock = pd.Timedelta(hours=23, minutes=59, seconds=59)
    end_known_at = (month_ends + cutoff_clock).tz_localize("America/New_York")
    closed = (month_ends.date <= tag_day) & (end_known_at <= cutoff)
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
