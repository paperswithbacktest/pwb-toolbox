"""Input selection for World Model edge recipes."""

from datetime import date
import json
import re
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from pyarrow import fs

from ._source import ENTITIES, HubSource, LocalSource, ORGANISATION, WorldModelNotAvailable, in_window, scan

EVENT_RECIPE_METHOD = "events:v2:filings-and-earnings-surprises"
RECIPE_FAMILY = {"text_similar": "TextSimilarity", "concerns": "Events", "nav_corr": "Strategy"}


_RECIPE_SHARD_YEAR = re.compile(r"(?:^|/)[^/]*?(?<!\d)(\d{4})(?:-\d{2})?\.parquet$")


def shard_year(path):
    match = _RECIPE_SHARD_YEAR.search(str(path).replace("\\", "/"))
    return int(match.group(1)) if match else None


def _projected_paths(source, name, cutoff):
    if isinstance(source, HubSource):
        from huggingface_hub import HfFileSystem

        sha, shards = source.snapshot(name)
        prefix = f"datasets/{ORGANISATION}/{name}@{sha}"
        paths = [f"{prefix}/{name}" for name in in_window(shards, cutoff.year)]
        return paths, fs.PyFileSystem(fs.FSSpecHandler(HfFileSystem(token=source.token)))
    return source.files(name, max_year=cutoff.year), None


def _dataset(inputs, cutoff, columns, date_column, *, year=None, section=None, before_day=None):
    paths, filesystem = inputs
    if year is not None:
        paths = [path for path in paths if shard_year(path) in (None, year)]
    if not paths:
        return pd.DataFrame()
    field = pq.read_schema(paths[0], filesystem=filesystem).field(date_column)

    def boundary(day):
        if pa.types.is_string(field.type) or pa.types.is_large_string(field.type):
            return day.isoformat()
        if pa.types.is_timestamp(field.type):
            return pd.Timestamp(day, tz=field.type.tz).to_pydatetime()
        return day

    end = cutoff.tz_convert("America/New_York").date() + pd.Timedelta(days=1)
    if before_day is not None:
        end = min(end, before_day)
    if year is not None:
        end = min(end, date(year + 1, 1, 1))
    expression = pc.field(date_column) < boundary(end)
    if year is not None:
        expression &= pc.field(date_column) >= boundary(date(year, 1, 1))
    if section is not None:
        expression &= pc.field("section") == section
    optional = ("acceptance_datetime",) if "acceptance_datetime" in columns else ()
    table = scan(paths, columns=list(columns), filter=expression, extra_columns=optional, filesystem=filesystem)
    return table.to_pandas() if table is not None else pd.DataFrame()


def _nav_publication(source):
    name = "Strategies-NAV"
    if isinstance(source, LocalSource):
        path = Path(source._directory(name)) / "publication.json"
        if not path.is_file():
            raise WorldModelNotAvailable(f"{name} requires publication.json with the pinned tag and publication time")
        metadata = json.loads(path.read_text())
        return metadata["tag"], pd.Timestamp(metadata["published_at"])
    if not isinstance(source, HubSource):
        raise WorldModelNotAvailable("Unsupported NAV snapshot source")
    from huggingface_hub import HfApi

    api = HfApi(token=source.token)
    repo = f"{ORGANISATION}/{name}"
    sha, _ = source.snapshot(name)
    published = api.list_repo_commits(repo, repo_type="dataset", revision=sha)[0].created_at
    tags = []
    for tag in api.list_repo_refs(repo, repo_type="dataset").tags:
        if tag.target_commit != sha:
            continue
        try:
            tags.append(date.fromisoformat(tag.name))
        except ValueError:
            continue
    if not tags:
        raise WorldModelNotAvailable(f"{name}@{sha[:8]} has no dated NAV tag")
    return max(tags).isoformat(), pd.Timestamp(published)


def read_recipe(model, relation, cutoff):
    source = model.source
    if relation == "text_similar":
        from ._text_recipes import PEER_SECTION, recipe

        inputs = _projected_paths(source, "Stocks-Yearly-Sections10K", cutoff)
        shard_years = [shard_year(path) for path in inputs[0]]
        first_year = min(shard_years) if shard_years and None not in shard_years else 1994
        columns = ("cik", "date", "symbol", "section", "text", "filing_url", "acceptance_datetime")

        def load(year):
            return _dataset(inputs, cutoff, columns, "date", year=year, section=PEER_SECTION)

        return recipe(load, range(first_year, cutoff.year + 1), cutoff, model.resolve_panel)
    if relation == "concerns":
        from ._event_recipe import DISCLOSURES, EARNINGS, TEXT, recipe

        basic = ("symbol", "date", "cik", "accession_number")
        disclosures = _dataset(_projected_paths(source, DISCLOSURES, cutoff), cutoff,
                               (*basic, "primary_category", "secondary_category", "tertiary_category"), "date")
        text = _dataset(_projected_paths(source, TEXT, cutoff), cutoff, basic, "date")
        earnings = _dataset(_projected_paths(source, EARNINGS, cutoff), cutoff, ("symbol", "datetime", "date_pub", "eps_surprise"), "datetime")
        def first_known(entity_ids):
            rows = model._read(ENTITIES, cutoff, pc.field("entity_id").isin(entity_ids),
                               columns=["entity_id", "known_at"])
            return rows.assign(known_at=pd.to_datetime(rows["known_at"], utc=True)).groupby("entity_id")["known_at"].min()

        return recipe(disclosures, text, earnings, cutoff, model.resolve_panel, first_known)
    if relation == "nav_corr":
        from ._nav_recipe import nav_input_end, recipe

        tag, publication = _nav_publication(source)
        if publication > cutoff:
            return pd.DataFrame()
        nav = _dataset(_projected_paths(source, "Strategies-NAV", cutoff), cutoff, ("slug", "date", "value"), "date",
                       before_day=nav_input_end(tag, cutoff))
        return recipe([nav], tag, publication, cutoff)
    raise ValueError(f"Unknown graph recipe: {relation}")
