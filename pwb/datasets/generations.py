"""Keep one generation of a dataset that publishes several side by side.

The World Model tables are append-only: each build adds a *whole* table under
``generations/<id>/`` (``family=<F>/generation=<id>/`` in ``WorldModel-Edges``)
and ``manifest.json`` names the current one. Reading every Parquet file returns
each row once per generation, so :func:`current_files` drops the superseded ones
from the file list before anything is downloaded. ``pwb.world_model`` applies
the same manifest rules.
"""

from __future__ import annotations

from contextvars import ContextVar
import json
from pathlib import Path
import re

from ..world_model._source import (
    UNIFIED_EDGES,
    WorldModelNotAvailable,
    _unified_families,
    _unified_shards,
    manifest_files,
)

#: ``load_dataset(all_generations=True)``, for its loader only.
ALL_GENERATIONS: ContextVar = ContextVar("pwb_all_generations", default=False)

MANIFEST = "manifest.json"
_GENERATION_PATH = re.compile(r"(^|/)(generations/[^/]+|family=[^/]+/generation=[^/]+)/")


def has_generations(paths) -> bool:
    """True when a repository path of ``paths`` lies under a generation folder."""
    return any(path is not None and _GENERATION_PATH.search(path) for path in paths)


def current_files(dataset_name: str, manifest_path) -> set:
    """The repository paths ``manifest.json`` (a local file) names as current."""
    table = dataset_name.removeprefix("PWB-Archive-")
    try:
        if table == UNIFIED_EDGES:
            families = _unified_families(Path(manifest_path))
            return {name for family in families for name in _unified_shards(families, family, None)}
        selected = manifest_files(manifest_path, table)
    except (WorldModelNotAvailable, OSError, ValueError, TypeError, KeyError) as exc:
        raise ValueError(_unreadable(dataset_name, exc)) from exc
    if selected is None:
        raise ValueError(_unreadable(dataset_name, "no current generation named"))
    return selected


def parse_manifest(dataset_name: str, content: bytes, directory) -> set:
    """:func:`current_files` for a manifest held in memory, written under ``directory``."""
    path = Path(directory) / MANIFEST
    try:
        json.loads(content)
    except ValueError as exc:
        raise ValueError(_unreadable(dataset_name, exc)) from exc
    path.write_bytes(content)
    return current_files(dataset_name, path)


def _unreadable(dataset_name: str, reason) -> str:
    return (
        f"{dataset_name}: several generations are published and {MANIFEST} does not say which "
        f"is current ({reason}). Pass all_generations=True to read every one of them."
    )
