"""Read and combine sealed WM9 lists for a local, technical shock simulation."""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from math import isfinite
from pathlib import Path
from warnings import warn
from zoneinfo import ZoneInfo

import pandas as pd
import pyarrow.dataset as ds

from .propagate import CHANNEL_WEIGHT, SHOCK_TYPES

NEW_YORK = ZoneInfo("America/New_York")
UNIT_KEY = ["shock_node", "shock_type"]
DEFAULT_MAX_AGE_DAYS = 45


@dataclass(frozen=True)
class ShockComponent:
    node: str
    kind: str
    intensity: float = 1.0


def _combined(frame):
    return frame.loc[frame["channel"].eq("combined")].copy()


def _compose(rows, components, channels, max_hops):
    combined = _combined(rows)
    known = set(combined.loc[combined["state"].ne("unknown"), "entity_id"])
    valid_unit = combined.loc[combined["state"].ne("unknown"), [*UNIT_KEY, "entity_id"]]
    eligible = rows[rows["channel"].isin(channels) & rows["order"].le(max_hops)].merge(
        valid_unit, on=[*UNIT_KEY, "entity_id"], validate="many_to_one",
    )
    weights = {(part.node, part.kind): part.intensity for part in components}
    intensity = pd.Series(
        [weights[key] for key in eligible[UNIT_KEY].itertuples(index=False, name=None)],
        index=eligible.index,
        dtype=float,
    )
    # Zero signifies a known path-free channel. It carries no impact sign.
    # float, not the column's dtype: under pandas 3 an empty selection keeps
    # the string dtype of an all-null column, which then refuses arithmetic.
    raw = pd.to_numeric(eligible["raw_score"], errors="raise").astype(float)
    if (raw.isna().any() or not raw.map(isfinite).all() or not raw.ge(0).all()
            or (~eligible["sign"].dropna().isin((-1, 1))).any()):
        raise ValueError("stored channel scores or signs are invalid")
    signs = pd.to_numeric(eligible["sign"], errors="raise").astype(float)
    if (raw.gt(0) & signs.isna()).any():
        raise ValueError("nonzero channel score has no sign")
    eligible["signed_impact"] = raw * signs.fillna(0) * intensity
    eligible["contribution"] = eligible["signed_impact"].abs()

    signed = eligible.groupby(["entity_id", "channel"], sort=True)["signed_impact"].sum().rename("net_impact")
    ranks = signed.abs().groupby(level="channel").rank(method="average", pct=True).rename("channel_rank")
    frame = ranks.to_frame().join(signed).reset_index()
    frame["weight"] = frame["channel"].map(CHANNEL_WEIGHT).astype(float)
    frame["weighted_rank"] = frame["channel_rank"] * frame["weight"]
    totals = frame.groupby("entity_id")[["weighted_rank", "weight"]].sum()
    impacts = {
        entity: group.set_index("channel")["net_impact"].to_dict()
        for entity, group in frame.groupby("entity_id")
    }

    main = frame.sort_values(
        ["entity_id", "weighted_rank", "channel"], ascending=[True, False, True],
    ).drop_duplicates("entity_id").rename(columns={"channel": "main_channel"})
    proof_columns = ["entity_id", "main_channel", "order", "path", "path_relations",
                     "evidence", "evidence_known_at", "confidence", "weight_imputed"]
    proof = eligible.sort_values(
        ["entity_id", "channel", "contribution", *UNIT_KEY], ascending=[True, True, False, True, True],
    ).drop_duplicates(["entity_id", "channel"]).drop(columns="main_channel").rename(columns={"channel": "main_channel"})
    ranked = main[["entity_id", "main_channel"]].merge(
        proof[proof_columns], on=["entity_id", "main_channel"], validate="one_to_one",
    ).merge(totals, left_on="entity_id", right_index=True, validate="one_to_one")
    ranked["score"] = 100 * ranked.pop("weighted_rank") / ranked.pop("weight")
    ranked["net_impact_by_channel"] = ranked["entity_id"].map(impacts)
    exposed = set(eligible.loc[eligible["contribution"].gt(0), "entity_id"])
    ranked["state"] = ranked["entity_id"].isin(exposed).map({True: "exposed", False: "not_exposed"})

    # A company can have no included channel while having first-order data.
    # Preserve it as covered, with no score in this channel selection.
    unscored = known - set(ranked["entity_id"])
    if unscored:
        ranked = pd.concat([ranked, pd.DataFrame({
            "entity_id": sorted(unscored), "state": "not_exposed",
        })], ignore_index=True)
    unknown = combined.loc[~combined["entity_id"].isin(known)].drop_duplicates("entity_id")
    return ranked, unknown


def simulate_shock(
    shards: str | Path,
    components,
    *,
    as_of: date,
    method: str,
    universe: str = "liquid1000",
    channels=None,
    max_hops: int = 2,
    limit: int = 20,
    available_at: datetime | None = None,
    max_age_days: int = DEFAULT_MAX_AGE_DAYS,
):
    """Serve the latest common stored lists, without reading graph edges.

    Composite scores rank absolute net magnitude within each channel on the
    union of the stored company rows. Signed impacts are retained per channel.
    With available_at=None, a snapshot can use lists published after as_of.
    Historical simulations should pass their explicit publication cutoff.
    Warn when the common snapshot is older than max_age_days.
    """
    day = date.fromisoformat(as_of) if isinstance(as_of, str) else as_of
    parts = tuple(components)
    if type(day) is not date or not 1 <= len(parts) <= 5 or not method:
        raise ValueError("an explicit date, method and one to five shock components are required")
    if any(not part.node or part.kind not in SHOCK_TYPES or not isfinite(part.intensity)
           or part.intensity == 0 for part in parts):
        raise ValueError("invalid shock component")
    keys = {(part.node, part.kind) for part in parts}
    if len(keys) != len(parts):
        raise ValueError("shock components must be distinct")
    if universe not in {"liquid1000", "all"} or max_hops not in {1, 2} or not 1 <= limit <= 20:
        raise ValueError("invalid universe, hop limit or company limit")
    if type(max_age_days) is not int or max_age_days < 0:
        raise ValueError("max_age_days must be a nonnegative integer")
    selected_channels = set(CHANNEL_WEIGHT if channels is None else channels)
    if not selected_channels or not selected_channels.issubset(CHANNEL_WEIGHT):
        raise ValueError("invalid exposure channels")

    source = ds.dataset(str(shards), format="parquet")
    base = (ds.field("as_of") <= day) & (ds.field("method") == method) & (ds.field("universe") == universe)
    if available_at is not None:
        if available_at.tzinfo is None:
            raise ValueError("available_at must be timezone aware")
        base &= ds.field("known_at") <= available_at
    query = None
    for part in parts:
        current = (ds.field("shock_node") == part.node) & (ds.field("shock_type") == part.kind)
        query = current if query is None else query | current
    base &= query
    headers = source.to_table(columns=[*UNIT_KEY, "as_of"], filter=base & (ds.field("channel") == "combined")).to_pandas()
    dates = headers.drop_duplicates(["as_of", *UNIT_KEY]).groupby("as_of").size()
    common = dates[dates.eq(len(keys))]
    if common.empty:
        raise LookupError("no point-in-time list is available for all requested components under this method")
    snapshot = max(common.index)
    rows = source.to_table(filter=base & (ds.field("as_of") == snapshot)).to_pandas()
    latest = rows.groupby(UNIT_KEY)["known_at"].transform("max")
    rows = rows[rows["known_at"].eq(latest)].copy()
    if rows.duplicated([*UNIT_KEY, "entity_id", "channel"]).any():
        raise ValueError("duplicate companies in a stored shock generation")
    cutoff = datetime.combine(snapshot + timedelta(days=1), time.min, NEW_YORK).astimezone(timezone.utc)
    if pd.to_datetime(rows["evidence_known_at"], utc=True).ge(cutoff).any():
        raise ValueError("stored source evidence exceeds the requested observation date")

    coverage = (
        rows[[*UNIT_KEY, "known_at", "n_universe", "n_scored", "n_unknown"]]
        .drop_duplicates().sort_values(UNIT_KEY)
    )
    if coverage.duplicated(UNIT_KEY).any():
        raise ValueError("stored lists have inconsistent coverage")
    stored_ranks = (
        len(parts) == 1 and parts[0].intensity == 1 and max_hops == 2 and selected_channels == set(CHANNEL_WEIGHT)
    )
    if stored_ranks:
        scores = _combined(rows)
        ranked = scores.loc[scores["state"].ne("unknown")]
        unknown = scores.loc[scores["state"].eq("unknown")]
    else:
        ranked, unknown = _compose(rows, parts, selected_channels, max_hops)
    age = (day - snapshot).days
    if age > max_age_days:
        warn(f"latest common shock snapshot is {age} days old ({snapshot})", RuntimeWarning, stacklevel=2)
    return {
        "requested_as_of": day, "snapshot_as_of": snapshot, "snapshot_age_days": age, "method": method,
        "universe": universe, "stored_ranks": stored_ranks,
        "channel_weights": {channel: CHANNEL_WEIGHT[channel] for channel in sorted(selected_channels)},
        "ranked_on": "stored_unit_ranking" if stored_ranks else "union_of_stored_rows",
        "coverage": coverage.reset_index(drop=True),
        "ranked": ranked.sort_values(["score", "entity_id"], ascending=[False, True]).head(limit).reset_index(drop=True),
        "unknown": unknown.head(limit).reset_index(drop=True),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=Path, required=True)
    parser.add_argument("--as-of", type=date.fromisoformat, required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--components", required=True, help="JSON array of node, kind and intensity")
    parser.add_argument("--available-at", type=datetime.fromisoformat)
    parser.add_argument("--universe", choices=("liquid1000", "all"), default="liquid1000")
    parser.add_argument("--max-hops", type=int, choices=(1, 2), default=2)
    parser.add_argument("--channel", action="append", choices=sorted(CHANNEL_WEIGHT))
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--max-age-days", type=int, default=DEFAULT_MAX_AGE_DAYS)
    options = parser.parse_args()
    result = simulate_shock(
        options.shards, [ShockComponent(**part) for part in json.loads(options.components)],
        as_of=options.as_of, method=options.method, available_at=options.available_at,
        universe=options.universe, max_hops=options.max_hops, channels=options.channel,
        limit=options.limit, max_age_days=options.max_age_days,
    )
    print(json.dumps({
        key: json.loads(value.to_json(orient="records", date_format="iso")) if isinstance(value, pd.DataFrame) else value
        for key, value in result.items()
    }, default=str, indent=2))


if __name__ == "__main__":
    main()
