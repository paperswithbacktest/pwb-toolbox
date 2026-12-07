"""Read the technology catalogue once its pinned archive parity is established."""

import json
from pathlib import Path
from warnings import warn

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
from pyarrow import dataset, fs

from ._source import (
    EDGES_PREFIX,
    ORGANISATION,
    HubSource,
    LocalSource,
    WorldModelNotAvailable,
    WorldModelUnpublished,
)
from .technology_kernel import EDGE_COLUMNS, PATENT_COLUMNS, technology_frame

CATALOGUE = "Stocks-Daily-Patents"
FAMILY = EDGES_PREFIX + "Technology"
CONSOLIDATED = "WorldModel-Edges"


def _manifest(source):
    if isinstance(source, LocalSource):
        if FAMILY in source.tables or CONSOLIDATED in source.tables:
            return None, None
        path = Path(source._directory(CATALOGUE)) / "manifest.json"
        if not path.is_file():
            return None, None
        return json.loads(path.read_bytes()), None

    from huggingface_hub import hf_hub_download

    # A pinned consolidated store is itself the source of historical edges.
    if source._revision_of(FAMILY) is not None or (
        isinstance(source.revision, dict) and source.revision.get(CONSOLIDATED)
    ):
        return None, None
    try:
        catalogue_sha, _ = source.snapshot(CATALOGUE)
        archive_sha, _ = source.snapshot(FAMILY)
    except WorldModelUnpublished:
        return None, None
    except WorldModelNotAvailable:
        warn(f"{CATALOGUE}: technology parity manifest unavailable, using the archive",
             RuntimeWarning, stacklevel=3)
        return None, None
    try:
        path = hf_hub_download(repo_id=f"{ORGANISATION}/{CATALOGUE}", repo_type="dataset",
                               filename="manifest.json", revision=catalogue_sha, token=source.token)
    except Exception:  # noqa: BLE001 - Hub downloads can fail via HTTP, transport or cache errors.
        warn(f"{CATALOGUE}: technology parity manifest unavailable, using the archive",
             RuntimeWarning, stacklevel=3)
        return None, None
    return json.loads(Path(path).read_bytes()), archive_sha


def _approved_generation(manifest, archive_sha):
    if manifest is None:
        return None
    generation = manifest
    if "generations" in manifest:
        generation, = (entry for entry in manifest["generations"] if entry["vintage"] == manifest["current"])
    proof = generation.get("technology_parity")
    if (
        proof is None
        or (archive_sha is not None and proof.get("archive_revision") != archive_sha)
        or proof.get("source_revision") != generation.get("source_revision")
        or proof.get("reference_generation") != generation.get("reference_generation")
        or proof.get("catalogue_built_at") != generation.get("built_at")
        or proof.get("expected_rows", 0) <= 0
        or proof.get("matched_rows") != proof["expected_rows"]
        or proof.get("earlier_known_at") != 0
        or not 0 <= proof.get("max_abs_weight_difference", float("inf")) <= 1e-6
    ):
        return None
    return generation


def read_technology(source, cutoff):
    """Return one frame from certified inputs, or None to retain archive service."""
    try:
        manifest, archive_sha = _manifest(source)
    except WorldModelUnpublished:
        return None
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise WorldModelNotAvailable(f"{CATALOGUE}: unreadable technology parity manifest") from error

    try:
        generation = _approved_generation(manifest, archive_sha)
        if generation is None:
            return None
        vintage = generation["source_revision"].removeprefix("patentsview:")
        final = generation["technology_parity"]["last_complete_window"]
        build_at = pd.Timestamp(generation["built_at"])
        if build_at.tzinfo is None:
            raise ValueError("generation timestamp has no timezone")
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise WorldModelNotAvailable(f"{CATALOGUE}: invalid technology parity manifest") from error

    filesystem = None
    if isinstance(source, HubSource):
        from huggingface_hub import HfFileSystem

        sha, shards = source.snapshot(CATALOGUE)
        paths = [f"datasets/{ORGANISATION}/{CATALOGUE}@{sha}/{path}" for path in shards]
        filesystem = fs.PyFileSystem(fs.FSSpecHandler(HfFileSystem(token=source.token)))
    else:
        paths = source.files(CATALOGUE, max_year=build_at.year)
    known = pc.field("known_at") <= pa.scalar(build_at.to_pydatetime(), type=pa.timestamp("us", tz="UTC"))
    if not paths:
        return pd.DataFrame(columns=EDGE_COLUMNS)
    shards = dataset.dataset(sorted(paths), format="parquet", filesystem=filesystem)
    if not set(PATENT_COLUMNS).issubset(shards.schema.names):
        raise WorldModelNotAvailable(f"{CATALOGUE}: missing columns for tech_similar")
    table = shards.to_table(columns=list(PATENT_COLUMNS), filter=known)
    # Rebuild the pinned release once at its own cutoff. An older reader date
    # can hide an edge, but must not recompute the release's ranking or weight.
    edges, _ = technology_frame(table.to_pandas(), range(1980, final + 1),
                                source_vintage=vintage, as_of=build_at)
    return edges.loc[edges["known_at"] <= cutoff] if not edges.empty else edges
