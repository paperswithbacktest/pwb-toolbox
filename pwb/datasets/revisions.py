"""Which revision of each Hub dataset a run read, and reading an older one.

A dataset of the Hub is a git repository: every republication is a commit, and
a replay of an archived strategy is only the same computation if it reads the
same commits. This module is the bookkeeping of that, with no network access
of its own (the loaders in :mod:`pwb.datasets` resolve and read):

* **Journal.** Every load notes the dataset and the commit it read
  (:func:`record`, called from ``prepared_cache.note_revision``).
  ``run_strategy`` exports what was read as ``run_report["input_revisions"]``
  (:func:`read_log`), so an archived card can store the commits it was run on.
* **Pins.** ``PWB_DATASET_REVISIONS="Name=sha,Name=sha"`` in the environment,
  or ``run_strategy(..., dataset_revisions={"Name": "sha"})`` for the length
  of one run, ask the loaders for an older commit of a dataset (a prefix of
  seven hexadecimal digits or more is enough). A dataset that is not listed is
  read at its latest commit, as before.

Pins apply to every read of the dataset -- the loaders, ``get_pricing``, the
cost tables, the point-in-time universe -- including the ones a strategy makes
itself, so a card is replayed without editing it.
"""

from __future__ import annotations

import os
import re
import threading
from contextlib import contextmanager

ENV_VAR = "PWB_DATASET_REVISIONS"
ORGANISATION = "paperswithbacktest"
#: Shortest prefix accepted: what ``git`` abbreviates to.
MIN_PREFIX = 7

_HEX = re.compile(r"^[0-9a-f]+$")
_LOCK = threading.RLock()
#: ``{dataset: sha or None}`` read since the log was last cleared.
_LOG: dict = {}
#: The last commit each dataset was read at since the process started (never
#: cleared with the log): what a memoised read reports again when it answers.
_LAST: dict = {}
#: Names (casefolded) of the pins a read has used.
_USED: set = set()
#: The pins of the run in progress (``run_strategy(dataset_revisions=...)``).
_RUN_PINS: dict | None = None
_GENERATION = 0
_LAST_EFFECTIVE: tuple | None = None


class DatasetRevisionError(ValueError):
    """A requested dataset revision is malformed, ambiguous or unavailable."""


def short_name(name) -> str:
    """``"Stocks-Daily-Price"`` for ``"paperswithbacktest/Stocks-Daily-Price"``."""
    return str(name).strip().removeprefix(f"{ORGANISATION}/")


def _key(name) -> str:
    return short_name(name).casefold()


def _clean_pin(name, sha) -> tuple[str, str]:
    prefix = str(sha).strip().lower()
    if not _HEX.match(prefix) or not MIN_PREFIX <= len(prefix) <= 40:
        raise DatasetRevisionError(
            f"revision {sha!r} for {short_name(name)!r}: expected {MIN_PREFIX} to 40 "
            "hexadecimal digits (a commit hash or an unambiguous prefix of one)"
        )
    return short_name(name), prefix


def parse(text) -> dict:
    """``{dataset: sha prefix}`` from ``"Name=sha,Name=sha"`` (spaces and newlines allowed)."""
    out: dict = {}
    for item in re.split(r"[,\s]+", str(text or "").strip()):
        if not item:
            continue
        name, sep, sha = item.partition("=")
        if not sep or not name.strip() or not sha.strip():
            raise DatasetRevisionError(
                f"{ENV_VAR}: {item!r} is not Name=sha (e.g. Stocks-Quarterly-IncomeStatement=6feec987)"
            )
        name, prefix = _clean_pin(name, sha)
        out[name] = prefix
    return out


def _normalise(mapping) -> dict:
    if not isinstance(mapping, dict):
        raise DatasetRevisionError(
            "dataset_revisions must be a dict {dataset name: commit sha}, "
            f"not {type(mapping).__name__}"
        )
    return dict(_clean_pin(name, sha) for name, sha in mapping.items())


def effective() -> dict:
    """The pins in force: the environment's, overridden by the run's own."""
    out = parse(os.getenv(ENV_VAR, ""))
    with _LOCK:
        run = dict(_RUN_PINS or {})
    by_key = {_key(n): n for n in out}
    for name, prefix in run.items():
        out.pop(by_key.get(_key(name), name), None)
        out[name] = prefix
    return out


def requested(name):
    """The sha prefix pinned for ``name``, or ``None`` (the latest revision)."""
    pins = effective()
    if not pins:
        return None
    wanted = _key(name)
    for pinned, prefix in pins.items():
        if _key(pinned) == wanted:
            with _LOCK:
                _USED.add(wanted)
            return prefix
    return None


def generation() -> int:
    """Changes whenever the pins in force change: a memo of a read checks it."""
    global _GENERATION, _LAST_EFFECTIVE
    with _LOCK:
        run = tuple(sorted((_key(n), p) for n, p in (_RUN_PINS or {}).items()))
        snapshot = (os.getenv(ENV_VAR, ""), run)  # raw: never raises on a bad value
        if snapshot != _LAST_EFFECTIVE:
            _LAST_EFFECTIVE = snapshot
            _GENERATION += 1
        return _GENERATION


@contextmanager
def pinned(mapping):
    """Pin ``mapping`` ({dataset: sha prefix}) for the length of the block.

    ``None`` or an empty mapping pins nothing and leaves the environment's pins
    alone. The pins are process-wide, not thread-local: the loaders read from
    worker threads.
    """
    global _RUN_PINS
    new = _normalise(mapping) if mapping else None
    if new is None:
        yield
        return
    with _LOCK:
        previous = _RUN_PINS
        _RUN_PINS = dict(new)
    try:
        yield
    finally:
        with _LOCK:
            _RUN_PINS = previous


def record(name, sha) -> None:
    """Note that a load read ``name`` at ``sha`` (``None``: at a revision nobody can name)."""
    name = short_name(name)
    sha = None if sha is None else str(sha)
    with _LOCK:
        if sha is None and _LOG.get(name):
            return
        _LOG[name] = sha
        if sha is not None:
            _LAST[name] = sha


def touch(name) -> None:
    """Note again the revision a memoised read of ``name`` answers with.

    A table read once per process (the cost tables, the point-in-time
    universe...) is not read again by the next run of the process, so its
    load would not reach the journal and ``input_revisions`` of the second run
    would lack it; the memo calls this on every answer instead. A pin on the
    dataset counts as used. Nothing is noted for a dataset never read.
    """
    name = short_name(name)
    requested(name)
    with _LOCK:
        sha = _LAST.get(name)
    if sha is not None:
        record(name, sha)


def read_log() -> dict:
    """``{dataset: sha}`` of the loads since the log was last cleared, sorted by name."""
    with _LOCK:
        return dict(sorted(_LOG.items()))


def clear_log() -> None:
    with _LOCK:
        _LOG.clear()
        _USED.clear()


def pin_report() -> dict:
    """What was asked and what was read: ``{"requested", "unused", "mismatched"}``.

    ``unused`` names the pins no load used (a mistyped name would otherwise
    read the latest revision without a word); ``mismatched`` the datasets read
    at a revision that does not start with the pin.
    """
    pins = effective()
    with _LOCK:
        used = set(_USED)
        log = dict(_LOG)
    by_key = {_key(n): sha for n, sha in log.items()}
    return {
        "requested": dict(sorted(pins.items())),
        "unused": sorted(n for n in pins if _key(n) not in used),
        "mismatched": sorted(
            n for n, prefix in pins.items()
            if _key(n) in used and not str(by_key.get(_key(n)) or "").startswith(prefix)
        ),
    }
