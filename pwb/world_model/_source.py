"""Where the World Model tables are read from: the Hub, or a local directory.

The tables are Parquet, sharded by the year of ``known_at`` (``train-2013.parquet``).
A read never needs a shard whose year is after the knowledge cutoff, so those
are neither downloaded nor opened. Rows are filtered inside the Parquet scan
(``pyarrow.dataset``), so asking for a few tickers does not materialise the
whole table.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.dataset as ds

ORGANISATION = "paperswithbacktest"
ENTITIES = "WorldModel-Entities"
IDENTIFIERS = "WorldModel-Identifiers"
EDGES_PREFIX = "WorldModel-Edges-"
UNIFIED_EDGES = "WorldModel-Edges"
#: Certified commit of the consolidated edge store read by default (data-api #306).
#: ``revision={"WorldModel-Edges": None}`` reads the per-family repositories instead.
DEFAULT_EDGES_REVISION = "b1cc3bb8624a0ceb30e4f75ec45e568f5ec326cd"
#: Legacy families whose repositories also shipped an ``entities.parquet`` (null
#: ``sign``) in each generation, with the first ``known_at`` of those entity
#: rows (UTC, at the revisions the store was certified against). From that
#: cutoff on, a read without a relation filter scanned them, so ``sign`` came
#: out float64 and an edge-less result kept its column dtypes. The
#: consolidated store holds edges only; the reader restores both.
LEGACY_ENTITIES_SINCE = {
    "Events": "1974-01-01T00:00:00+00:00",
    "Evidence": "2026-09-12T16:27:46+00:00",
    "Markets": "1974-01-01T00:00:00+00:00",
    "Strategy": "2026-11-26T19:00:59+00:00",
}
LEGACY_ENTITY_FAMILIES = frozenset(LEGACY_ENTITIES_SINCE)
INPUT_OUTPUT = EDGES_PREFIX + "InputOutput"
#: A directory holding one sub-directory per table (``WorldModel-Identifiers/``...).
LOCAL_DIR_ENV = "PWB_WORLD_MODEL_DIR"

_SHARD_YEAR = re.compile(r"(?:^|/)[^/]*?(\d{4})\.parquet$")


class WorldModelNotAvailable(LookupError):
    """A World Model table is not published, not reachable, or not readable with this token."""


class WorldModelUnpublished(WorldModelNotAvailable):
    """The requested World Model table is absent from the source."""


class WorldModelAccessNotGranted(WorldModelNotAvailable):
    """The table is a public gated dataset and this token's access request is not approved yet."""


def _http_status(exc):
    failure = exc.__cause__ or exc
    return failure, getattr(getattr(failure, "response", None), "status_code", None)


def _is_gated(exc) -> bool:
    """A refusal of a public gated repository: ``GatedRepoError``, else HTTP 403."""
    failure, status = _http_status(exc)
    try:
        from huggingface_hub.errors import GatedRepoError
    except ImportError:  # pragma: no cover - older huggingface_hub
        GatedRepoError = ()
    return (bool(GatedRepoError) and isinstance(failure, GatedRepoError)) or status == 403


def _access_error(repo_id: str, what: str, exc) -> WorldModelNotAvailable:
    """The error for a Hub read that failed: gated access pending, or a private/unreadable repository."""
    if _is_gated(exc):
        return WorldModelAccessNotGranted(
            f"{repo_id}: access not granted yet. Request access on "
            f"https://huggingface.co/datasets/{repo_id} (approval is tied to a Papers With Backtest "
            "subscription), then read it with the HF_ACCESS_TOKEN of the approved account, "
            f"or read a local build with local_dir= / {LOCAL_DIR_ENV}."
        )
    return WorldModelNotAvailable(
        f"{repo_id}: {what} ({type(exc).__name__}). The repository is private or this token cannot "
        "read it: check that it is published and that HF_ACCESS_TOKEN can read it, "
        f"or read a local build with local_dir= / {LOCAL_DIR_ENV}."
    )


def shard_year(path: str):
    """Year in a shard's file name (``train-2013.parquet`` -> 2013), or ``None``."""
    found = _SHARD_YEAR.search(path.replace(os.sep, "/"))
    return int(found.group(1)) if found else None


def in_window(paths: list[str], max_year) -> list[str]:
    """The shards that can hold rows with ``known_at`` up to ``max_year``."""
    if max_year is None:
        return list(paths)
    return [p for p in paths if (shard_year(p) is None or shard_year(p) <= max_year)]


def scan(paths: list[str], columns=None, filter=None, *, extra_columns=(), filesystem=None) -> pa.Table | None:
    """Filtered read of Parquet files; ``None`` when there is no file."""
    if not paths:
        return None
    dataset = ds.dataset(sorted(paths), format="parquet", filesystem=filesystem)
    if extra_columns:
        # Older shards can predate an optional edge field. Keep their rows and
        # read the field as null there, using its type from a newer shard.
        schema = dataset.schema
        missing = set(extra_columns).difference(schema.names)
        if missing:
            for fragment in dataset.get_fragments():
                for field in fragment.physical_schema:
                    if field.name in missing:
                        schema = schema.append(field)
                        missing.remove(field.name)
                if not missing:
                    break
            dataset = dataset.replace_schema(schema)
    if columns is not None:
        columns = [c for c in columns if c in dataset.schema.names]
    return dataset.to_table(columns=columns, filter=filter)


def manifest_files(path, table: str) -> set[str] | None:
    """Return exact catalog paths, retaining separately published BEA editions."""
    try:
        manifest = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise TypeError("expected a JSON object")
        if "current" not in manifest and "generations" not in manifest:
            return None  # Local build receipt without a catalog pointer.
        current = manifest["current"]
        generations = [
            entry for entry in manifest["generations"]
            if entry.get("vintage") == current or entry.get("method") == current
        ]
        if not current or len(generations) != 1:
            raise ValueError("expected one current generation")
        current_files = {name for name in generations[0]["files"] if name.endswith(".parquet")}
        if not current_files:
            raise ValueError("current generation has no Parquet shards")
        if table == INPUT_OUTPUT and "known_at" in generations[0]:
            # BEA entries hold different editions, while other catalogs rebuild a snapshot.
            # The reader applies the requested cutoff to the editions' publication timestamps.
            return {name for entry in manifest["generations"] for name in entry["files"]
                    if name.endswith(".parquet")}
        return current_files
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        raise WorldModelNotAvailable(f"{table}: unreadable catalog manifest ({exc})") from exc


def _unified_families(path: Path) -> dict:
    manifest = json.loads(path.read_bytes())
    families = manifest["families"]
    if manifest["schema_version"] != 1 or not isinstance(families, dict) or any(
        not re.fullmatch(r"[A-Z][A-Za-z0-9]*", family) or family == "Research" for family in families
    ):
        raise ValueError("unsupported edge catalogue")
    return families


def _unified_shards(families, family, max_year):
    if family not in families:
        return None
    spec = families[family]
    generation = spec["current"]
    entry = spec["generations"][generation]
    if entry["id"] != generation or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._+-]*", generation):
        raise ValueError("invalid generation")
    if entry["parity"] != {"missing": 0, "extra": 0} or not entry["files"]:
        raise ValueError("parity is unverified")
    pattern = re.escape(f"family={family}/generation={generation}/") + r"train-\d{4}\.parquet"
    if any(not re.fullmatch(pattern, name) for name in entry["files"]):
        raise ValueError("invalid shard path")
    return in_window(sorted(entry["files"]), max_year)


class LocalSource:
    """Tables read from a directory: ``<root>/<Table>/**.parquet``.

    A catalog manifest selects its published snapshot or the BEA editions. Local build directories
    without a catalog pointer can hold several build receipts, one per generation;
    the newest by name is read. ``tables`` maps a table name to a directory directly.
    """

    def __init__(self, root: str | None = None, tables: dict | None = None):
        self.root = os.path.expanduser(root) if root else None
        self.tables = {k: os.path.expanduser(v) for k, v in (tables or {}).items()}

    def describe(self) -> str:
        return f"local directory {self.root}" if self.root else "local directories"

    def _directory(self, table: str) -> str:
        if table in self.tables:
            return self.tables[table]
        if self.root is None:
            raise WorldModelUnpublished(f"{table}: no local directory given for it")
        directory = os.path.join(self.root, table)
        if not os.path.exists(directory):
            raise WorldModelUnpublished(f"{table}: not found in {self.root}")
        if not os.path.isdir(directory):
            raise WorldModelNotAvailable(f"{table}: unreadable table directory {directory}")
        if os.path.exists(os.path.join(directory, "manifest.json")):
            return directory
        generations = sorted(
            d for d in os.listdir(directory)
            if os.path.exists(os.path.join(directory, d, "manifest.json"))
        )
        return os.path.join(directory, generations[-1]) if generations else directory

    def files(self, table: str, max_year=None, *, subdirectory: str | None = None) -> list[str]:
        directory = self._directory(table)
        manifest = Path(directory) / "manifest.json"
        if manifest.is_file() and (selected := manifest_files(manifest, table)) is not None:
            root = Path(directory).resolve()
            paths = [root / name for name in sorted(selected)]
            if any(not p.resolve().is_relative_to(root) or not p.is_file() for p in paths):
                raise WorldModelNotAvailable(f"{table}: current generation lists missing or invalid Parquet paths")
            if subdirectory is not None:
                paths = [p for p in paths if p.relative_to(root).parts[0] == subdirectory]
            if not paths:
                raise WorldModelNotAvailable(f"{table}: no Parquet shards in {subdirectory!r}")
            return in_window([str(p) for p in paths], max_year)
        paths = []
        if subdirectory is not None:
            directory = os.path.join(directory, subdirectory)
        for dirpath, _dirs, names in os.walk(directory):
            paths.extend(os.path.join(dirpath, n) for n in names if n.endswith(".parquet"))
        if not paths:
            raise WorldModelNotAvailable(f"{table}: no Parquet file under {directory}")
        return in_window(sorted(paths), max_year)

    def _edge_catalogue(self):
        try:
            root = Path(self._directory(UNIFIED_EDGES)).resolve()
        except WorldModelUnpublished:
            return None, {}
        try:
            families = _unified_families(root / "manifest.json")
        except (OSError, ValueError, TypeError, KeyError) as error:
            raise WorldModelNotAvailable(f"{UNIFIED_EDGES}: unreadable local edge catalogue") from error
        return root, families

    def unified_edge_files(self, table: str, max_year: int) -> list[str] | None:
        """Use a certified candidate when no explicit legacy directory overrides it."""
        if not table.startswith(EDGES_PREFIX) or table == EDGES_PREFIX + "Research" or table in self.tables:
            return None
        root, families = self._edge_catalogue()
        family = table.removeprefix(EDGES_PREFIX)
        try:
            names = _unified_shards(families, family, max_year)
            if names is None:
                return None
            paths = [root / name for name in names]
            if any(not path.resolve().is_relative_to(root) or not path.is_file() for path in paths):
                raise ValueError("inaccessible shard")
        except (OSError, ValueError, TypeError, KeyError) as error:
            raise WorldModelNotAvailable(f"{UNIFIED_EDGES}: unreadable current {family} generation") from error
        return [str(path) for path in paths]

    def edge_families(self) -> list[str]:
        roots = [self.root] if self.root else []
        names = {t for t in self.tables if t.startswith(EDGES_PREFIX)}
        for root in roots:
            if os.path.isdir(root):
                names.update(d for d in os.listdir(root) if d.startswith(EDGES_PREFIX))
        _, unified = self._edge_catalogue()
        names.update(EDGES_PREFIX + family for family in unified)
        return sorted(names)


class HubSource:
    """Tables read from the Hugging Face Hub (private datasets: a token is needed).

    ``revision`` pins every table to one commit (``str``), or each table to its
    own (``{"WorldModel-Identifiers": "<sha>", ...}``); unpinned tables are
    read at their current revision, which the prepared-data cache records.
    The edge families are read from the consolidated ``WorldModel-Edges``
    store at :data:`DEFAULT_EDGES_REVISION` unless the mapping sets
    ``WorldModel-Edges`` itself (``None`` reads the per-family repositories)
    or pins a family; a ``str`` revision keeps the per-family repositories.
    """

    def __init__(self, revision=None, token=None):
        # Edge pins given by the caller, before the consolidated default is added.
        self._explicit_edges = isinstance(revision, dict) and any(
            table == UNIFIED_EDGES or table.startswith(EDGES_PREFIX) for table in revision
        )
        if revision is None:
            revision = {UNIFIED_EDGES: DEFAULT_EDGES_REVISION}
        elif isinstance(revision, dict) and UNIFIED_EDGES not in revision:
            revision = {**revision, UNIFIED_EDGES: DEFAULT_EDGES_REVISION}
        self.revision = revision
        self.token = token if token is not None else (os.getenv("HF_ACCESS_TOKEN") or None)
        self._snapshots: dict = {}
        self._edge_snapshot = None

    def describe(self) -> str:
        return "the Hugging Face Hub"

    def _revision_of(self, table: str):
        if isinstance(self.revision, dict):
            return self.revision.get(table)
        return self.revision

    def snapshot(self, table: str) -> tuple[str, list[str]]:
        """``(commit sha, Parquet shards)`` of a table."""
        if table in self._snapshots:
            return self._snapshots[table]
        from ..datasets import _hub_snapshot, _list_hf_split_parquet_files
        from ..datasets import prepared_cache as _prepared

        repo_id = f"{ORGANISATION}/{table}"
        revision = self._revision_of(table)
        try:
            if revision is None:
                sha, files = _hub_snapshot(repo_id, self.token)
            else:
                from huggingface_hub import HfApi

                info = HfApi(token=self.token).dataset_info(repo_id, revision=revision)
                sha, files = info.sha, sorted(s.rfilename for s in info.siblings)
                _prepared.note_revision("hub", repo_id, sha)
        except Exception as exc:  # noqa: BLE001 - one message for every cause
            from huggingface_hub.errors import RepositoryNotFoundError

            failure, status = _http_status(exc)
            if isinstance(failure, RepositoryNotFoundError) and status == 404:
                raise WorldModelNotAvailable(
                    f"{repo_id} returned 404; the repository may be absent or private "
                    "and inaccessible to the supplied credentials."
                ) from exc
            raise _access_error(repo_id, "could not be read", exc) from exc
        selected = None
        if "manifest.json" in files:
            from huggingface_hub import hf_hub_download

            try:
                path = hf_hub_download(
                    repo_id=repo_id, repo_type="dataset", filename="manifest.json", revision=sha, token=self.token,
                )
            except Exception as exc:
                # Listing a public gated repository works without approval: the
                # refusal comes here, on the first file.
                if _is_gated(exc):
                    raise _access_error(repo_id, "", exc) from exc
                raise WorldModelNotAvailable(f"{repo_id}@{sha[:8]}: could not read the catalog manifest") from exc
            selected = manifest_files(path, table)
            if selected is not None and selected - set(files):
                raise WorldModelNotAvailable(f"{repo_id}@{sha[:8]}: manifest lists missing shards")
        shards = sorted(selected) if selected is not None else _list_hf_split_parquet_files(files, "train")
        if not shards:
            raise WorldModelNotAvailable(f"{repo_id}@{sha[:8]} holds no train shard")
        self._snapshots[table] = (sha, shards)
        return self._snapshots[table]

    def files(self, table: str, max_year=None, *, subdirectory: str | None = None) -> list[str]:
        from huggingface_hub import hf_hub_download

        sha, shards = self.snapshot(table)
        if subdirectory is not None:
            shards = [name for name in shards if name.startswith(subdirectory + "/")]
            if not shards:
                raise WorldModelNotAvailable(f"{table}@{sha[:8]}: no Parquet shards in {subdirectory!r}")
        try:
            return [
                hf_hub_download(
                    repo_id=f"{ORGANISATION}/{table}", repo_type="dataset",
                    filename=name, revision=sha, token=self.token,
                )
                for name in in_window(shards, max_year)
            ]
        except Exception as exc:
            if _is_gated(exc):
                raise _access_error(f"{ORGANISATION}/{table}", "", exc) from exc
            raise

    def _edge_catalogue(self):
        if self._edge_snapshot is not None:
            return self._edge_snapshot
        from huggingface_hub import HfApi, hf_hub_download

        from ..datasets import prepared_cache

        repo = f"{ORGANISATION}/{UNIFIED_EDGES}"
        try:
            info = HfApi(token=self.token).dataset_info(repo, revision=self.revision[UNIFIED_EDGES])
            path = hf_hub_download(repo_id=repo, repo_type="dataset", filename="manifest.json",
                                   revision=info.sha, token=self.token)
        except Exception as error:
            raise _access_error(repo, "could not read the pinned edge catalogue", error) from error
        try:
            families = _unified_families(Path(path))
        except (OSError, ValueError, TypeError, KeyError) as error:
            raise WorldModelNotAvailable(f"{UNIFIED_EDGES}: unreadable pinned edge catalogue") from error
        self._edge_snapshot = info.sha, families, {item.rfilename for item in info.siblings}
        prepared_cache.note_revision("hub", repo, info.sha)
        return self._edge_snapshot

    def unified_edge_files(self, table: str, max_year: int) -> list[str] | None:
        """Use a pinned consolidated commit while preserving any explicit family pin."""
        if (
            not isinstance(self.revision, dict) or not self.revision.get(UNIFIED_EDGES)
            or not table.startswith(EDGES_PREFIX) or table == EDGES_PREFIX + "Research" or table in self.revision
        ):
            return None
        sha, families, available = self._edge_catalogue()
        family = table.removeprefix(EDGES_PREFIX)
        try:
            names = _unified_shards(families, family, max_year)
            if names is None:
                return None
            if set(names) - available:
                raise ValueError("missing shard")
        except (ValueError, TypeError, KeyError) as error:
            raise WorldModelNotAvailable(f"{UNIFIED_EDGES}: unreadable current {family} generation") from error
        from huggingface_hub import hf_hub_download

        repo = f"{ORGANISATION}/{UNIFIED_EDGES}"
        try:
            return [hf_hub_download(repo_id=repo, repo_type="dataset", filename=name, revision=sha,
                                    token=self.token) for name in names]
        except Exception as error:
            raise _access_error(repo, f"could not read the pinned {family} shards", error) from error

    def edge_families(self) -> list[str]:
        unified = set()
        if isinstance(self.revision, dict):
            pinned = {table for table in self.revision if table.startswith(EDGES_PREFIX)}
            if self.revision.get(UNIFIED_EDGES):
                _, families, _ = self._edge_catalogue()
                unified = {EDGES_PREFIX + family for family in families}
            if self._explicit_edges and (pinned or unified):
                return sorted(pinned | unified)
        from huggingface_hub import HfApi

        try:
            found = HfApi(token=self.token).list_datasets(author=ORGANISATION, search=EDGES_PREFIX)
            names = sorted(d.id.split("/", 1)[1] for d in found)
        except Exception as exc:  # noqa: BLE001
            raise WorldModelNotAvailable(
                f"the {EDGES_PREFIX}<Family> datasets could not be listed on the Hub "
                f"({type(exc).__name__}); pass families=[...] explicitly"
            ) from exc
        # By default the families absent from the consolidated store
        # (Research, TextSimilarity) are still listed and read as before.
        return sorted(unified.union(n for n in names if n.startswith(EDGES_PREFIX)))
