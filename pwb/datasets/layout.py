"""Which Parquet files of a repository make up which table.

Most datasets hold one table under ``data/train-*.parquet``. Others hold several
(``data/daily.parquet`` next to ``data/contracts.parquet``, or one directory per
table), name their shards after a date or a stamp, or add later shards next to
the first ones. The tables are read off the paths, before any download:

* ``data/``, a generation (``generations/<id>/``, ``family=<F>/generation=<id>/``),
  a release (``releases/<id>/``) and a year directory are packaging, not a table;
* a directory below them is a table (``holdings``, ``legacy/futures_only``), or one
  table per file stem when it holds several (``daily``, ``contracts``);
* a directory with shards named after a date or a stamp alone (``20261210T...``)
  is one table, whatever its other files are called (``backfill``).
"""

from __future__ import annotations

import re

DEFAULT_SPLIT = "train"

_PACKAGING = re.compile(r"(?:^|/)(?:generations/[^/]+|releases/[^/]+|family=[^/]+/generation=[^/]+)(?=/|$)")
_RELEASE = re.compile(r"(?:^|/)releases/([^/]+)/")
_PERIOD_DIR = re.compile(r"\d{4}(?:-\d{2}){0,2}")


class SeveralTablesError(ValueError):
    """A dataset of several tables was asked for without naming one."""

    def __init__(self, dataset_name: str, names):
        self.tables = list(names)
        super().__init__(
            f"{dataset_name} holds several tables: {', '.join(self.tables)}. "
            f"Choose one with split=, e.g. load_dataset({dataset_name!r}, split={self.tables[0]!r})."
        )


class MixedTablesWarning(UserWarning):
    """Several tables of a dataset were read into one frame."""


def _directory(path: str) -> str:
    """The directory of ``path`` without its packaging."""
    folder = path.rpartition("/")[0]
    parts = [p for p in _PACKAGING.sub("", folder).split("/") if p]
    if parts and parts[0] == "data":
        parts = parts[1:]
    return "/".join(p for p in parts if not _PERIOD_DIR.fullmatch(p))


def _stem(path: str) -> str:
    """The table a file name spells: ``contracts`` for ``contracts-A.parquet``,
    ``train`` for every ``train-...``, ``""`` for a date or a stamp."""
    tokens = path.rpartition("/")[2].removesuffix(".parquet").split("-")
    if tokens[0] == DEFAULT_SPLIT:
        return DEFAULT_SPLIT
    name = []
    for token in tokens:
        if any(c.isdigit() for c in token) or re.fullmatch(r"[A-Z]", token):
            break
        name.append(token)
    return "-".join(name)


def tables(repo_files) -> dict:
    """``{table: [paths]}`` of a repository, in order of name."""
    folders: dict = {}
    for path in sorted(f for f in repo_files if f.endswith(".parquet")):
        folders.setdefault(_directory(path), {}).setdefault(_stem(path), []).append(path)
    out: dict = {}
    for folder, stems in folders.items():
        if "" in stems or len(stems) == 1:
            stem = "" if "" in stems else next(iter(stems))
            if folder:
                name = folder
            elif stem in ("", DEFAULT_SPLIT):
                # Next to other tables, the one at the root goes by its directory.
                name = "data" if len(folders) > 1 else DEFAULT_SPLIT
            else:
                name = stem
            out[name] = sorted(path for paths in stems.values() for path in paths)
        else:
            for stem, files in stems.items():
                out[f"{folder}/{stem}" if folder else stem] = files
    return dict(sorted(out.items()))


def latest_release(files) -> list:
    """``files`` without the superseded ``releases/<id>/`` (the highest id is kept)."""
    def order(release):
        return [(0, int(t), "") if t.isdigit() else (1, 0, t) for t in re.findall(r"\d+|\D+", release)]

    releases = {m.group(1) for m in map(_RELEASE.search, files) if m}
    if len(releases) < 2:
        return list(files)
    newest = max(releases, key=order)
    return [f for f in files if (m := _RELEASE.search(f)) is None or m.group(1) == newest]


def appended(repo_files, selected, split: str) -> list:
    """The ``<split>-append-*`` shards lying next to ``selected`` and not in it."""
    folders = {path.rpartition("/")[0] for path in selected}
    chosen = set(selected)
    return sorted(
        path for path in repo_files
        if path.endswith(".parquet") and path not in chosen
        and path.rpartition("/")[0] in folders
        and path.rpartition("/")[2].startswith(f"{split}-append-")
    )


def mixed(repo_files, selected) -> list:
    """The names of the tables ``selected`` spans, when there are several."""
    chosen = set(selected)
    names = [name for name, files in tables(repo_files).items() if chosen.intersection(files)]
    return names if len(names) > 1 else []


def select(dataset_name: str, repo_files, split: str, by_name) -> list:
    """The files of ``split`` in a repository.

    ``by_name(files, split)`` is the rule on file names
    (``_list_hf_split_parquet_files``). What it finds is kept, with the shards
    appended to it. When it finds nothing, ``split`` is looked for among the
    :func:`tables`; the default split is then the only table of the dataset.
    """
    found = by_name(repo_files, split)
    if found:
        return found + appended(repo_files, found, split)
    known = tables(repo_files)
    if split in known:
        return known[split]
    if split == DEFAULT_SPLIT and len(known) == 1:
        return next(iter(known.values()))
    if split == DEFAULT_SPLIT and known:
        raise SeveralTablesError(dataset_name, known)
    raise ValueError(
        f"No parquet files found for split '{split}' in dataset 'paperswithbacktest/{dataset_name}'."
        + (f" Its tables: {', '.join(known)}." if known else "")
    )
