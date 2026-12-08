"""Reader of the World Model: ``resolve`` and ``get_graph`` at a date, point-in-time."""

from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from . import _pit
from ._recipes import EVENT_RECIPE_METHOD, RECIPE_FAMILY, read_recipe
from ._security_recipe import (
    BOUNDARY_SCHEMA_METADATA, CLASS_COLUMNS, IDENTITY_VERSION_KEY, SECURITY_MASTER, SERIES_VERSION_KEY, issuer_edges,
    latest_versions,
)
from ._source import (
    EDGES_PREFIX,
    ENTITIES,
    IDENTIFIERS,
    LEGACY_ENTITIES_SINCE,
    LOCAL_DIR_ENV,
    HubSource,
    LocalSource,
    WorldModelNotAvailable,
    WorldModelUnpublished,
    scan,
)

#: Relation vocabulary of the contract (§4), copied here on purpose: the
#: reader checks a caller's spelling without importing the producer's code.
RELATIONS = frozenset({
    "io_flow", "customer_of", "supplier_to", "geo_exposure", "text_similar", "text_change",
    "tech_similar", "common_owner", "port_exposure", "issuer_of", "in_sector", "concerns", "nav_corr",
})
#: Relations never stored: ``supplier_to`` is ``customer_of`` reversed;
#: ``in_sector`` comes from the Sectors table.
DERIVED = {"supplier_to": "customer_of"}
NOT_READ_HERE = {"in_sector"}

IDENTIFIER_KEYS = ["scheme", "value"]
ENTITY_KEYS = ["entity_id"]
EDGE_KEYS = ["src", "dst", "relation", "method"]
EDGE_COLUMNS = [
    "src", "dst", "relation", "weight", "sign", "valid_from", "valid_to", "known_at",
    "source", "source_doc", "confidence", "method", "evidence",
]
IDENTIFIER_COLUMNS = [
    "entity_id", "scheme", "value", "valid_from", "valid_to", "known_at", "source", "confidence", "vintage",
]
ENTITY_COLUMNS = [
    "entity_id", "entity_type", "name", "country", "valid_from", "valid_to", "known_at",
    "source", "source_doc", "vintage",
]
#: ``get_graph(period=...)``: ``None`` tests the intervals on the date;
#: ``"latest_known"`` returns each edge's latest period known at ``as_of``.
LATEST_KNOWN = "latest_known"
PERIODS = (None, LATEST_KNOWN)
DETAIL_COLUMNS = ["cik", "name", "source", "confidence", "valid_from", "valid_to", "known_at"]
SECURITY_COLUMNS = CLASS_COLUMNS + ["cik", "composite_figi", "cusip"]
#: Edge columns of a store shard once its storage columns are dropped.
STORED_EDGE_SCHEMA = pa.schema([
    ("src", pa.string()), ("dst", pa.string()), ("relation", pa.string()), ("weight", pa.float32()),
    ("sign", pa.int8()), ("valid_from", pa.date32()), ("valid_to", pa.date32()),
    ("known_at", pa.timestamp("us", tz="UTC")), ("source", pa.string()), ("source_doc", pa.string()),
    ("confidence", pa.float32()), ("method", pa.string()), ("evidence", pa.string()),
])
#: Ticker sources whose interval end is a projection, not an observation: the
#: producer keeps a ticker read on an SEC filing cover valid for 180 days after
#: the last filing that shows it (``MAX_COVER_AGE``), past a rename it has not
#: seen yet. The SecurityMaster identity table records the observed end.
COVER_SOURCES = ("sec_xbrl_notes:", "sec_xbrl_cover:")
MASTER_BOUND_COLUMNS = ["entity_id", "ticker", "valid_from", "valid_to", "known_at"]
PRICE_SERIES_COLUMNS = [
    "series_symbol", "preferred_series_symbol", "entity_id", "composite_figi",
    "valid_from", "valid_to", "known_at", "requires_successor_observation", "series_status", "duplicate_of",
]


def _known_filter(cutoff) -> ds.Expression:
    return pc.field("known_at") <= pa.scalar(pd.Timestamp(cutoff).to_pydatetime(),
                                            type=pa.timestamp("us", tz="UTC"))


def _frame(table: pa.Table | None, columns: list[str], *, keep_schema=False) -> pd.DataFrame:
    if table is None or (table.num_rows == 0 and not keep_schema):
        return _pit.typed(pd.DataFrame({c: pd.Series(dtype="object") for c in columns}))
    return _pit.typed(table.to_pandas(date_as_object=False))


class WorldModel:
    """Point-in-time reader of the World Model tables.

    Parameters
    ----------
    revision : str or dict, optional
        Hub commit to read, for every table (``str``) or per table
        (``{"WorldModel-Identifiers": "<sha>"}``). A backtest is reproducible
        from ``(as_of, method, revision)``. The edge families are read from
        the consolidated ``WorldModel-Edges`` store at its certified commit
        (``pwb.world_model._source.DEFAULT_EDGES_REVISION``); set
        ``WorldModel-Edges`` in the mapping to another commit, or to ``None``
        to read the per-family ``WorldModel-Edges-<Family>`` repositories
        (rollback). Explicit legacy family pins take precedence, and the
        families the store does not hold (Research, TextSimilarity) are read
        from their own repositories. Default: the current revision of every
        other table.
    local_dir : str, optional
        Read a local build instead of the Hub: a directory holding one
        sub-directory per table. Default: ``$PWB_WORLD_MODEL_DIR`` if set.
    tables : dict, optional
        Table name -> directory, for local tables kept elsewhere.
    token : str, optional
        Hub token; default ``$HF_ACCESS_TOKEN``, else the logged-in one. The
        tables are private.

    Every method takes an ``as_of``: nothing published after it is read
    (``known_at <= as_of``), and the intervals are tested at its date. See
    :func:`pwb.world_model.resolve` for how a date is turned into a
    knowledge cutoff.
    """

    def __init__(self, revision=None, local_dir=None, tables=None, token=None):
        local_dir = local_dir if local_dir is not None else os.getenv(LOCAL_DIR_ENV)
        if local_dir or tables:
            if revision is not None:
                raise ValueError("revision pins a Hub read; a local build has none")
            self.source = LocalSource(local_dir, tables)
        else:
            self.source = HubSource(revision=revision, token=token)

    # ------------------------------------------------------------------
    # Raw reads
    # ------------------------------------------------------------------

    def _read(self, table: str, cutoff, filter=None, columns=None, *, extra_columns=()) -> pd.DataFrame:
        cutoff = pd.Timestamp(cutoff)
        expression = _known_filter(cutoff)
        if filter is not None:
            expression = expression & filter
        unified = self.source.unified_edge_files(table, cutoff.year)
        files = self.source.files(table, max_year=cutoff.year) if unified is None else unified
        if table == IDENTIFIERS:
            empty = IDENTIFIER_COLUMNS
        elif table == ENTITIES:
            empty = ENTITY_COLUMNS
        else:
            empty = EDGE_COLUMNS
        scanned = scan(files, columns=columns, filter=expression, extra_columns=extra_columns)
        if unified is not None and scanned is not None:
            storage = {"family"}
            if table != EDGES_PREFIX + "SupplyChain":
                storage.add("resolution")
            scanned = scanned.drop([name for name in scanned.column_names if name in storage])
        family = table.removeprefix(EDGES_PREFIX)
        legacy_entities = (
            unified is not None and filter is None and not extra_columns and family in LEGACY_ENTITIES_SINCE
            and (cutoff if cutoff.tzinfo else cutoff.tz_localize("UTC")) >= pd.Timestamp(LEGACY_ENTITIES_SINCE[family])
        )
        if legacy_entities and scanned is None:
            # No store shard is that old, while the per-family files were not
            # sharded by year: an empty part with the stored edge schema.
            scanned = STORED_EDGE_SCHEMA.empty_table()
        frame = _frame(scanned, columns or empty, keep_schema=bool(extra_columns) or legacy_entities)
        if legacy_entities:
            # Keep what the per-family repository returned: its entity rows
            # (null sign), scanned by an unfiltered read, made ``sign``
            # float64 and kept the part, typed, when no edge was visible.
            if pd.api.types.is_integer_dtype(frame["sign"]):
                frame["sign"] = frame["sign"].astype("float64")
            frame.attrs["keep_when_empty"] = True
        return frame

    # ------------------------------------------------------------------
    # Views at one date
    # ------------------------------------------------------------------

    def identifiers(self, as_of, *, scheme=None, values=None, entity_ids=None, date=None) -> pd.DataFrame:
        """The Identifiers rows valid at ``as_of`` as they were known then.

        ``date`` (default: the date of ``as_of``) is the world date the
        intervals are tested on; ``as_of`` stays the knowledge cutoff.
        """
        cutoff, day = _pit.as_of_point(as_of)
        if date is not None:
            day = _pit.world_dates([date]).iloc[0]
        expression = None
        if scheme is not None:
            expression = pc.field("scheme") == scheme
        if values is not None:
            if scheme is None:
                raise ValueError("values= needs a scheme=")
            normalized = _pit.normalize_values(pd.Series(list(values)), scheme)
            expression = expression & pc.field("value").isin(normalized.dropna().unique().tolist())
        if entity_ids is not None:
            clause = pc.field("entity_id").isin(list(entity_ids))
            expression = clause if expression is None else expression & clause
        rows = self._read(IDENTIFIERS, cutoff, expression)
        return _pit.view(rows, IDENTIFIER_KEYS, cutoff, day).reset_index(drop=True)

    def entities(self, as_of, *, entity_ids=None, date=None) -> pd.DataFrame:
        """The Entities versions valid at ``as_of`` as they were known then."""
        cutoff, day = _pit.as_of_point(as_of)
        if date is not None:
            day = _pit.world_dates([date]).iloc[0]
        expression = None if entity_ids is None else pc.field("entity_id").isin(list(entity_ids))
        rows = self._read(ENTITIES, cutoff, expression)
        return _pit.view(rows, ENTITY_KEYS, cutoff, day).reset_index(drop=True)

    # ------------------------------------------------------------------
    # resolve
    # ------------------------------------------------------------------

    def resolve(self, ticker, as_of, scheme: str = "ticker_us", *, details: bool = False, date=None):
        """``entity_id`` of ``ticker`` at ``as_of``, or ``None`` when it does not resolve.

        With ``details=True``, a dict (``entity_id``, ``cik``, ``name``,
        ``source``, ``confidence``, ``valid_from``, ``valid_to``, ``known_at``)
        or ``None``. Nothing is guessed: no row, no answer.
        """
        cutoff, day = _pit.as_of_point(as_of)
        if date is not None:
            day = _pit.world_dates([date]).iloc[0]
        queries = pd.DataFrame({
            "ticker": [ticker],
            "_cutoff": pd.Series([cutoff], dtype=_pit._KNOWN_DTYPE),
            "_date": pd.Series([day], dtype=_pit._DATE_DTYPE),
        })
        out = self._resolve_queries(queries, scheme, details)
        row = out.iloc[0]
        if pd.isna(row["entity_id"]):
            return None
        if not details:
            return row["entity_id"]
        found = {c: (None if pd.isna(row[c]) else row[c]) for c in ["entity_id"] + DETAIL_COLUMNS}
        for column in ("valid_from", "valid_to"):
            if found[column] is not None:
                found[column] = pd.Timestamp(found[column]).date()
        if found["confidence"] is not None:
            found["confidence"] = float(found["confidence"])
        return found

    def resolve_panel(self, tickers, dates, *, pairs: bool = False, scheme: str = "ticker_us",
                      as_of=None, details: bool = False) -> pd.DataFrame:
        """Vectorised :meth:`resolve` over a panel: one row per ``(ticker, date)``.

        By default every ticker is resolved at every date (the cross product);
        ``pairs=True`` zips two sequences of equal length instead. Each date is
        its own knowledge cutoff -- what a backtest needs -- unless ``as_of``
        sets one cutoff for all rows (then ``dates`` are only world dates).

        Columns: ``ticker``, ``date``, ``entity_id`` (missing when not
        resolved), and with ``details=True`` those of :meth:`resolve`. The
        cost is two sorts and two as-of joins, linear in rows and queries.
        """
        tickers = list(pd.Series(tickers, dtype="object"))
        dates = list(pd.Series(dates, dtype="object")) if not isinstance(dates, pd.DatetimeIndex) else list(dates)
        if pairs and len(tickers) != len(dates):
            raise ValueError(f"pairs=True needs as many dates as tickers ({len(tickers)} != {len(dates)})")
        if not tickers or not dates:
            columns = ["ticker", "date", "entity_id"] + (DETAIL_COLUMNS if details else [])
            return pd.DataFrame(columns=columns)
        # Dates are converted once each, before the cross product repeats them.
        if as_of is None:
            cutoffs, days = _pit.as_of_points(dates)
        else:
            cutoff, _ = _pit.as_of_point(as_of)
            days = _pit.world_dates(dates)
            cutoffs = pd.Series([cutoff] * len(days), dtype=_pit._KNOWN_DTYPE)
        if pairs:
            query_tickers = tickers
        else:
            query_tickers = np.repeat(np.array(tickers, dtype="object"), len(dates)).tolist()
            take = np.tile(np.arange(len(dates)), len(tickers))
            cutoffs = cutoffs.iloc[take].reset_index(drop=True)
            days = days.iloc[take].reset_index(drop=True)
        queries = pd.DataFrame({"ticker": query_tickers, "_cutoff": cutoffs, "_date": days})
        out = self._resolve_queries(queries, scheme, details)
        out.insert(1, "date", days)
        return out

    def _resolve_queries(self, queries: pd.DataFrame, scheme: str, details: bool) -> pd.DataFrame:
        queries = queries.reset_index(drop=True)
        queries["scheme"] = scheme
        queries["value"] = _pit.normalize_values(queries["ticker"], scheme).astype("object")
        wanted = queries["value"].dropna().unique().tolist()
        max_cutoff = queries["_cutoff"].max()
        rows = self._read(
            IDENTIFIERS, max_cutoff,
            (pc.field("scheme") == scheme) & pc.field("value").isin(wanted),
        )
        rows = _pit.prepare(rows, IDENTIFIER_KEYS)
        hit = _pit.match(rows, IDENTIFIER_KEYS, queries.dropna(subset=["value"]))
        position = pd.Series(-1, index=queries.index, dtype="int64")
        position.loc[hit.index] = hit.to_numpy()
        resolved = position >= 0
        resolved, bounds = self._master_bounds(queries, rows, position, resolved, scheme)
        out = pd.DataFrame({"ticker": queries["ticker"].to_numpy()})
        out["entity_id"] = pd.Series(pd.NA, index=queries.index, dtype="object")
        if resolved.any():
            picked = rows.iloc[position[resolved].to_numpy()]
            out.loc[resolved, "entity_id"] = picked["entity_id"].to_numpy()
        if details:
            out = self._details(out, queries, rows, position, resolved, bounds)
        return out

    def _master_bounds(self, queries, rows, position, resolved, scheme):
        """Bound the SEC-cover ticker intervals by the SecurityMaster identity rows.

        A ``ticker_us`` match read on a filing cover (:data:`COVER_SOURCES`)
        ends at a projection. When the SecurityMaster lists the same entity
        and ticker at the query's cutoff, the date must fall in one of its
        intervals: otherwise the ticker no longer names the entity (``EQR``
        after its 2026-08-18 rename was still resolved until 2027-01-26), and
        the interval returned is the intersection of both. Pairs the
        SecurityMaster does not list are left as they are.

        Returns the updated ``resolved`` mask and the bounds
        (``valid_from``/``valid_to`` by query position), or ``None``.
        """
        if scheme != "ticker_us" or not resolved.any():
            return resolved, None
        picked = rows.iloc[position[resolved].to_numpy()]
        cover = picked["source"].astype("string").str.startswith(COVER_SOURCES).fillna(False).to_numpy(bool)
        if not cover.any():
            return resolved, None
        index = resolved[resolved].index[cover]
        asked = pd.DataFrame({
            "_query": index,
            "entity_id": picked["entity_id"].to_numpy()[cover],
            "ticker": queries.loc[index, "value"].to_numpy(),
            "_cutoff": queries.loc[index, "_cutoff"].to_numpy(),
            "_date": queries.loc[index, "_date"].to_numpy(),
        })
        try:
            master = self._read_security_master(
                asked["_cutoff"].max(), "data", MASTER_BOUND_COLUMNS,
                filter=pc.field("ticker").isin(asked["ticker"].unique().tolist()),
            )
        except WorldModelUnpublished:
            return resolved, None
        except WorldModelNotAvailable as exc:
            warnings.warn(f"filing-cover ticker ends left as projected: {exc}", stacklevel=5)
            return resolved, None
        if master.empty:
            return resolved, None
        pairs = asked.merge(_pit.typed(master), on=["entity_id", "ticker"])
        pairs = pairs[pairs["known_at"] <= pairs["_cutoff"]]
        if pairs.empty:
            return resolved, None
        # The SecurityMaster's reading rule: the latest version of each interval.
        pairs = latest_versions(pairs, ["_query", "valid_from"])
        holds = (pairs["valid_from"] <= pairs["_date"]) & (
            pairs["valid_to"].isna() | (pairs["_date"] < pairs["valid_to"])
        )
        holding = pairs[holds].sort_values(["_query", "valid_from"]).drop_duplicates("_query", keep="last")
        dropped = sorted(set(pairs["_query"]) - set(holding["_query"]))
        resolved = resolved.copy()
        resolved.loc[dropped] = False
        return resolved, holding.set_index("_query")[["valid_from", "valid_to"]]

    def _details(self, out, queries, rows, position, resolved, bounds=None) -> pd.DataFrame:
        for column in DETAIL_COLUMNS:
            out[column] = pd.Series(np.nan, index=out.index, dtype="object")
        if not resolved.any():
            return self._typed_details(out)
        picked = rows.iloc[position[resolved].to_numpy()]
        for column in ("source", "confidence", "valid_from", "valid_to", "known_at"):
            out.loc[resolved, column] = picked[column].to_numpy()
        if bounds is not None and not bounds.empty:
            start = pd.to_datetime(out.loc[bounds.index, "valid_from"])
            end = pd.to_datetime(out.loc[bounds.index, "valid_to"])
            master_start = pd.to_datetime(bounds["valid_from"])
            master_end = pd.to_datetime(bounds["valid_to"])
            out.loc[bounds.index, "valid_from"] = np.maximum(start, master_start).to_numpy(object)
            out.loc[bounds.index, "valid_to"] = end.where(
                master_end.isna() | (end.notna() & (end <= master_end)), master_end
            ).to_numpy(object)

        matched = pd.DataFrame({
            "_query": np.flatnonzero(resolved.to_numpy()),
            "entity_id": out.loc[resolved, "entity_id"].to_numpy(),
            "_cutoff": queries.loc[resolved, "_cutoff"].to_numpy(),
            "_date": queries.loc[resolved, "_date"].to_numpy(),
        })
        max_cutoff = matched["_cutoff"].max()
        entity_ids = matched["entity_id"].unique().tolist()

        # CIK: the cik identifiers of the matched entities, read with the same rule.
        cik_rows = self._read(
            IDENTIFIERS, max_cutoff,
            (pc.field("scheme") == "cik") & pc.field("entity_id").isin(entity_ids),
        )
        if not cik_rows.empty:
            candidates = matched.merge(
                cik_rows[["entity_id", "value"]].drop_duplicates(), on="entity_id"
            )
            candidates["scheme"] = "cik"
            prepared = _pit.prepare(cik_rows, IDENTIFIER_KEYS)
            hit = _pit.match(prepared, IDENTIFIER_KEYS, candidates)
            candidates["_row"] = hit.to_numpy()
            candidates = candidates[candidates["_row"] >= 0]
            same = prepared["entity_id"].to_numpy()[candidates["_row"].to_numpy()] == candidates["entity_id"].to_numpy()
            candidates = candidates[same].sort_values(["_query", "value"]).drop_duplicates("_query")
            out.loc[candidates["_query"].to_numpy(), "cik"] = candidates["value"].to_numpy()

        # Name: the Entities version valid then, as known then.
        try:
            entity_rows = self._read(ENTITIES, max_cutoff, pc.field("entity_id").isin(entity_ids))
        except WorldModelNotAvailable as exc:
            warnings.warn(f"names left missing: {exc}", stacklevel=4)
            return self._typed_details(out)
        prepared = _pit.prepare(entity_rows, ENTITY_KEYS)
        hit = _pit.match(prepared, ENTITY_KEYS, matched)
        found = hit.to_numpy() >= 0
        out.loc[matched["_query"].to_numpy()[found], "name"] = prepared["name"].to_numpy()[hit.to_numpy()[found]]
        return self._typed_details(out)

    @staticmethod
    def _typed_details(out: pd.DataFrame) -> pd.DataFrame:
        return out.astype({"confidence": "float64"}).assign(
            valid_from=lambda f: pd.to_datetime(f["valid_from"]),
            valid_to=lambda f: pd.to_datetime(f["valid_to"]),
            known_at=lambda f: pd.to_datetime(f["known_at"], utc=True),
        )

    # ------------------------------------------------------------------
    # get_graph
    # ------------------------------------------------------------------

    def _read_security_master(self, cutoff, subdirectory, columns, filter=None):
        try:
            paths = self.source.files(SECURITY_MASTER, max_year=cutoff.year, subdirectory=subdirectory)
            for path in paths:
                metadata = pq.read_schema(path).metadata or {}
                if any(metadata.get(key) != value for key, value in BOUNDARY_SCHEMA_METADATA.items()):
                    raise WorldModelNotAvailable(
                        f"{SECURITY_MASTER}: {path} lacks the point-in-time boundary format; "
                        "select a generation built with the dated boundary proofs."
                    )
            expression = _known_filter(cutoff) if filter is None else _known_filter(cutoff) & filter
            table = scan(paths, columns=columns, filter=expression)
            if table is not None and (missing := set(columns) - set(table.column_names)):
                raise ValueError(f"missing columns: {', '.join(sorted(missing))}")
        except WorldModelNotAvailable:
            raise
        except Exception as exc:
            raise WorldModelNotAvailable(f"{SECURITY_MASTER}: unreadable {subdirectory} shards ({exc})") from exc
        return _frame(table, columns)

    def security_master(self, as_of, *, price_series=False) -> pd.DataFrame:
        """Return dated identity rows, or the price-series map, known at the cutoff.

        The half-open intervals are preserved for consumers testing a session.
        For a mapped successor, use it only if its price observation exists.
        """
        cutoff, _ = _pit.as_of_point(as_of)
        if price_series:
            return latest_versions(self._read_security_master(cutoff, "price-series", PRICE_SERIES_COLUMNS),
                                   SERIES_VERSION_KEY)
        return latest_versions(self._read_security_master(cutoff, "data", SECURITY_COLUMNS), IDENTITY_VERSION_KEY)

    def edge_families(self) -> list[str]:
        """Names of the ``WorldModel-Edges-<Family>`` datasets this source holds."""
        return self.source.edge_families()

    def get_graph(self, as_of, relations=None, method=None, *, date=None, families=None,
                  period=None, columns: list[str] | None = None, recipes: bool = False) -> pd.DataFrame:
        """Edges of the graph as it was knowable at ``as_of``.

        Parameters
        ----------
        as_of : date-like
            Knowledge cutoff (``known_at <= as_of``) and, unless ``date`` is
            given, the date the intervals ``[valid_from, valid_to)`` are tested on.
        relations : str or list of str, optional
            Relations to return (§4 vocabulary); default every stored one.
            ``supplier_to`` is derived from ``customer_of`` (``src``/``dst``
            swapped). Explicit ``issuer_of`` uses stored edges when present at
            the cutoff. Without stored issuer edges it can derive them from
            SecurityMaster. Explicit ``families`` selects stored edges only.
            ``in_sector`` is not served by this reader.
        method : str, list of str, ``"latest"`` or ``"all"``, optional
            Extractor(s) to read. Default (``None`` / ``"latest"``): for each
            relation, the method whose latest publication visible at ``as_of``
            is the most recent -- a later re-extraction replaces an earlier
            one, never mixes with it. ``"all"`` keeps every method side by side.
        date : date-like, optional
            World date for the interval test, when it differs from ``as_of``.
        families : list of str, optional
            ``WorldModel-Edges-<Family>`` datasets to read; default all of them.
        period : ``None`` or ``"latest_known"``, optional
            Default (``None``): for each edge key ``(src, dst, relation,
            method)``, the rows of its latest publication with ``known_at <=
            as_of`` are kept, then those whose interval holds the date.
            ``"latest_known"``: the reader picks the vintage instead of the
            date -- for each edge, among the rows with ``known_at <= as_of``,
            those of the most recent period (largest ``valid_from``), in their
            latest publication, whatever ``valid_to`` says. A FY2023 edge
            published in 2025 is read at 2026-01-01 even though its interval
            ended in 2024, and is invisible at 2025-01-01, where the latest
            period then known is read instead. The period chosen is returned in
            a ``reference_period`` column (its ``valid_from``). ``date`` does
            not apply.
        recipes : bool, optional
            Compute explicitly requested C105 relations from pinned inputs.
            The default keeps the published families and existing recipe routing.
        columns : list of str, optional
            Extra stored edge fields to append to the default projection.
            A field must exist in a selected shard at the cutoff. Its value
            is null for edges from shards without that field.

        Raises :class:`WorldModelNotAvailable` when no Edges dataset exists.
        """
        if period not in PERIODS:
            raise ValueError(f"unknown period {period!r}; expected one of {sorted(map(str, PERIODS))}")
        if period == LATEST_KNOWN and date is not None:
            raise ValueError("period='latest_known' picks the latest period itself; date= does not apply")
        if columns is not None and (not isinstance(columns, list) or
                                    any(not isinstance(column, str) or not column for column in columns)):
            raise TypeError("columns must be a list of non-empty edge column names")
        default_columns = EDGE_COLUMNS + (["reference_period"] if period == LATEST_KNOWN else [])
        extra_columns = tuple(column for column in dict.fromkeys(columns or []) if column not in default_columns)
        cutoff, day = _pit.as_of_point(as_of)
        if date is not None:
            day = _pit.world_dates([date]).iloc[0]
        requested = self._relations(relations)
        stored = None if requested is None else sorted({DERIVED.get(r, r) for r in requested})

        derive_issuer = families is None and stored is not None and "issuer_of" in stored
        explicit_families = None if families is None else {
            name.removeprefix(EDGES_PREFIX) for name in families
        }
        selected = {
            relation for relation in stored or ()
            if relation in RECIPE_FAMILY
            and (recipes or (relation == "concerns" and method == EVENT_RECIPE_METHOD))
            and not (relation == "concerns" and method == "events:v1")
            and (explicit_families is None or RECIPE_FAMILY[relation] in explicit_families)
        }
        computed = [_pit.typed(frame) for relation in sorted(selected)
                    if not (frame := read_recipe(self, relation, cutoff)).empty]
        if stored is not None:
            stored = [relation for relation in stored if relation not in selected]
        technology = None
        parts = []
        if stored is None or stored:
            families = self.edge_families() if families is None else families
            families = [f if f.startswith(EDGES_PREFIX) else EDGES_PREFIX + f for f in families]
            expression = None if stored is None else pc.field("relation").isin(stored)
            if not extra_columns and (stored is None or "tech_similar" in stored):
                from ._technology_recipe import FAMILY, read_technology

                if FAMILY in families:
                    technology = read_technology(self.source, cutoff)
                    if technology is not None:
                        families = [family for family in families if family != FAMILY]
            parts = [self._read(family, cutoff, expression, extra_columns=extra_columns) for family in families]
            if technology is not None:
                parts.append(_pit.typed(technology))
        derived_issuer = None
        stored_issuer = any(part["relation"].eq("issuer_of").any() for part in parts)
        if derive_issuer and not stored_issuer:
            try:
                master = latest_versions(self._read_security_master(cutoff, "data", CLASS_COLUMNS),
                                         IDENTITY_VERSION_KEY)
            except WorldModelUnpublished:
                pass
            else:
                derived_issuer = issuer_edges(master, cutoff)
        if not families and not selected and derived_issuer is None and technology is None:
            raise WorldModelNotAvailable(
                f"no {EDGES_PREFIX}<Family> dataset is published yet in "
                f"{self.source.describe()}: the graph has no edges to return"
            )
        parts.extend(computed)
        available = {column for part in parts for column in part.columns}
        missing = [column for column in extra_columns if column not in available]
        if missing:
            raise ValueError(f"edge column(s) absent from the selected shards at the cutoff: {missing}")
        parts = [p for p in parts if not p.empty or p.attrs.get("keep_when_empty")]
        if derived_issuer is not None and not derived_issuer.empty:
            parts.append(derived_issuer)
        if not parts:
            empty = self._empty_edges()
            if period == LATEST_KNOWN:
                empty["reference_period"] = empty["valid_from"]
            for column in extra_columns:
                empty[column] = pd.Series(dtype="object")
            return empty
        edges = pd.concat(parts, ignore_index=True)

        if isinstance(method, str) and method not in ("latest", "all"):
            edges = edges[edges["method"] == method]
        elif isinstance(method, (list, tuple, set)):
            edges = edges[edges["method"].isin(list(method))]

        if period == LATEST_KNOWN:
            edges = _pit.latest_period(edges, EDGE_KEYS, cutoff)
        elif derived_issuer is None:
            edges = _pit.latest_publication(edges, EDGE_KEYS, cutoff)
        else:
            # The recipe recomputes all its intervals at the cutoff, and two
            # dates can have distinct evidence within one projection.
            is_issuer = (edges["relation"] == "issuer_of") & (edges["source"] == SECURITY_MASTER)
            edges = pd.concat([_pit.latest_publication(edges[~is_issuer], EDGE_KEYS, cutoff),
                               edges[is_issuer]], ignore_index=True)
        if method is None or method == "latest":
            edges = self._latest_method(edges)
        if period == LATEST_KNOWN:
            edges = edges.assign(reference_period=edges["valid_from"])
        else:
            edges = _pit.valid_on(edges, day)

        if requested is not None:
            frames = []
            for relation in requested:
                if relation in DERIVED:
                    reverse = edges[edges["relation"] == DERIVED[relation]].copy()
                    reverse[["src", "dst"]] = reverse[["dst", "src"]].to_numpy()
                    reverse["relation"] = relation
                    frames.append(reverse)
                else:
                    frames.append(edges[edges["relation"] == relation])
            edges = pd.concat(frames, ignore_index=True) if frames else edges.iloc[0:0]
        projection = [column for column in default_columns if column in edges.columns]
        for column in extra_columns:
            if column not in edges:
                edges[column] = None
            projection.append(column)
        return edges[projection].sort_values(["relation", "src", "dst", "method"]).reset_index(drop=True)

    @staticmethod
    def _relations(relations):
        if relations is None:
            return None
        if isinstance(relations, str):
            relations = [relations]
        relations = list(dict.fromkeys(relations))
        unknown = sorted(set(relations) - RELATIONS)
        if unknown:
            raise ValueError(f"unknown relation(s) {unknown}; the vocabulary is {sorted(RELATIONS)}")
        refused = sorted(set(relations) & NOT_READ_HERE)
        if refused:
            raise NotImplementedError(
                f"{refused} are derived from WorldModel-Sectors, which this reader does not serve yet"
            )
        return relations

    @staticmethod
    def _latest_method(edges: pd.DataFrame) -> pd.DataFrame:
        if edges.empty:
            return edges
        per_method = edges.groupby(["relation", "method"], as_index=False)["known_at"].max()
        per_method = per_method.sort_values(["relation", "known_at", "method"])
        chosen = per_method.drop_duplicates("relation", keep="last")[["relation", "method"]]
        return edges.merge(chosen, on=["relation", "method"])

    @staticmethod
    def _empty_edges() -> pd.DataFrame:
        return _pit.typed(pd.DataFrame({c: pd.Series(dtype="object") for c in EDGE_COLUMNS}))


_MODELS: dict = {}


def _model(revision=None, local_dir=None) -> WorldModel:
    key = (repr(revision), local_dir if local_dir is not None else os.getenv(LOCAL_DIR_ENV))
    if key not in _MODELS:
        _MODELS[key] = WorldModel(revision=revision, local_dir=local_dir)
    return _MODELS[key]


def resolve(ticker, as_of, scheme: str = "ticker_us", *, details: bool = False, date=None,
            revision=None, local_dir=None):
    """``entity_id`` of an identifier at ``as_of``, point-in-time; ``None`` if unresolved.

    ``as_of`` is both the knowledge cutoff and the date the mapping must hold:

    * a date or a naive midnight timestamp means the end of that day, New York
      time (23:59:59.999999) -- a backtest deciding on day T's close may use
      what was published during T;
    * a naive timestamp with a time is that New York instant; a timezone-aware
      one is that instant.

    Rows published after the cutoff are never read. ``date`` tests the
    intervals on another day than ``as_of`` (e.g. today's knowledge of who held
    a ticker in 2010 -- not point-in-time, for research only).

    ``scheme`` is any identifier scheme of the table (``ticker_us``, ``cik``,
    ``cusip``, ``figi``...). ``details=True`` returns a dict with ``cik``,
    ``name``, ``source``, ``confidence`` and the matched interval.

    >>> resolve("TGX", "2012-06-01")                    # doctest: +SKIP
    """
    return _model(revision, local_dir).resolve(ticker, as_of, scheme, details=details, date=date)


def resolve_panel(tickers, dates, *, pairs: bool = False, scheme: str = "ticker_us", as_of=None,
                  details: bool = False, revision=None, local_dir=None) -> pd.DataFrame:
    """:func:`resolve` over a panel of tickers x dates, in one vectorised pass.

    See :meth:`WorldModel.resolve_panel`. Each date is its own knowledge
    cutoff, so the panel is point-in-time row by row.
    """
    return _model(revision, local_dir).resolve_panel(
        tickers, dates, pairs=pairs, scheme=scheme, as_of=as_of, details=details
    )


def security_master(as_of, *, price_series=False, revision=None, local_dir=None) -> pd.DataFrame:
    """SecurityMaster rows knowable at ``as_of``, or the dated price-series map."""
    return _model(revision, local_dir).security_master(as_of, price_series=price_series)


def get_graph(as_of, relations=None, method=None, *, date=None, families=None, period=None,
              revision=None, local_dir=None, columns: list[str] | None = None, recipes: bool = False) -> pd.DataFrame:
    """Edges knowable at ``as_of`` and true on its date (or, with
    ``period="latest_known"``, of their latest period known then).
    See :meth:`WorldModel.get_graph`."""
    return _model(revision, local_dir).get_graph(
        as_of, relations=relations, method=method, date=date, families=families, period=period,
        columns=columns, recipes=recipes,
    )


__all__ = ["WorldModel", "WorldModelNotAvailable", "get_graph", "resolve", "resolve_panel", "security_master"]
