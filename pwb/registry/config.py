"""``.pwb/registry.yml`` discovery, and validation of what a run declares."""

import math
import re
from pathlib import Path

import yaml

from .errors import ConfigError

RELATIVE = Path(".pwb") / "registry.yml"
# What may be sent, and the default. The config and the series stay on the machine unless asked;
# why and fails_if always do, and the questions unless asked. ``notes``, of 0.2.16 and 0.2.17, is read and ignored.
SEND = {"config": False, "notes": False, "names": True, "metrics": True, "repo_name": False, "subfolder": False,
        "series": False, "questions": False}
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._ -]{0,79}\Z")

# Limits that keep a return series, a dataset or a source file out of a declared config.
MAX_TEXT = 500
MAX_VALUE_TEXT = 200
MAX_NUMBER_LIST = 24
MAX_NUMBERS = 64
MAX_LIST = 500
MAX_DEPTH = 6
DATASET = re.compile(r"[A-Za-z][A-Za-z0-9._/-]{0,99}\Z")
REVISION = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:+-]{0,99}\Z")
MAX_DATASETS = 20


#: What a run's author may conclude: a closed list, never free text.
VERDICTS = ("rejected", "passed", "inconclusive")


def verdict(value) -> str:
    if value not in VERDICTS:
        raise ConfigError(f"verdict must be one of {', '.join(VERDICTS)}: {value!r}")
    return value


#: What a run's author may state about it, each yes or no.
GATES = ("costs", "tradewind", "paper")
MAX_STRESS = 8


def gate(name_, passed) -> None:
    if name_ not in GATES or not isinstance(passed, bool):
        raise ConfigError(f"check takes one of {', '.join(GATES)}, then True or False")


def find(start=None) -> Path:
    """Nearest ``.pwb/registry.yml`` from ``start`` upwards, never above the git repository."""
    here = Path(start or Path.cwd()).resolve()
    for folder in (here, *here.parents):
        if (folder / RELATIVE).is_file():
            return folder / RELATIVE
        if (folder / ".git").exists():
            break
    raise ConfigError(f"no {RELATIVE} found from {here}; run `python -m pwb.registry init`")


def name(value, what) -> str:
    if not isinstance(value, str) or not NAME.match(value):
        raise ConfigError(f"{what} must be 1-80 letters, digits, spaces, '.', '_' or '-': {value!r}")
    return value


def load(path) -> dict:
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ConfigError(f"invalid YAML in {path}: {error}") from None
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} must be a mapping")
    unknown = set(raw) - {"project", "send", "book", "on_duplicate", "selection", "fingerprint",
                      "sync"}
    if unknown:
        raise ConfigError(f"unknown keys in {path}: {sorted(map(str, unknown))}")
    send = raw.get("send") or {}
    # A typo here would silently send what the user meant to hide.
    if not isinstance(send, dict) or set(send) - set(SEND) \
            or not all(isinstance(v, bool) for v in send.values()):
        raise ConfigError(f"send accepts {', '.join(SEND)}, each yes or no")
    on_duplicate = raw.get("on_duplicate", "warn")
    if on_duplicate not in ("warn", "block"):
        raise ConfigError("on_duplicate must be warn or block")
    sync = raw.get("sync", False)
    if not isinstance(sync, bool):
        raise ConfigError("sync must be yes or no")
    selection = raw.get("selection")
    if selection is not None:
        ok = (isinstance(selection, dict) and set(selection) == {"trials", "sharpe_std"}
              and type(selection["trials"]) is int and selection["trials"] >= 1
              and type(selection["sharpe_std"]) in (int, float)
              and 0 < selection["sharpe_std"] < math.inf)
        if not ok:
            raise ConfigError("selection needs trials (integer) and sharpe_std (annualised, > 0)")
    fingerprint = raw.get("fingerprint") or {}
    if not isinstance(fingerprint, dict) or set(fingerprint) - {"include", "exclude"} or not all(
            isinstance(v, list) and all(isinstance(x, str) and x for x in v)
            for v in fingerprint.values()):
        raise ConfigError("fingerprint accepts include and exclude, each a list of file patterns")
    book = raw.get("book")
    return {
        "project": name(raw.get("project"), "project"),
        "send": {key: send.get(key, default) for key, default in SEND.items()},
        "book": None if book is None else name(book, "book"),
        "on_duplicate": on_duplicate,
        "sync": sync,
        "selection": selection,
        "fingerprint": {key: fingerprint.get(key, []) for key in ("include", "exclude")},
    }


def text(value, what) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{what} is required")
    value = " ".join(value.split())
    if len(value) > MAX_TEXT:
        raise ConfigError(f"{what} is longer than {MAX_TEXT} characters")
    return value


def params(config) -> dict:
    """A JSON copy of the run parameters."""
    if not isinstance(config, dict):
        raise ConfigError("config must be a dict")
    numbers = 0

    def walk(value, depth):
        nonlocal numbers
        if depth > MAX_DEPTH:
            raise ConfigError("config is nested too deeply")
        if type(value).__module__ == "numpy" and getattr(value, "ndim", None) == 0:
            value = value.item()
        if value is None or isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            numbers += 1
            if isinstance(value, float) and not math.isfinite(value):
                raise ConfigError("config holds a non-finite number")
            # 1 and 1.0 are the same parameter.
            return int(value) if isinstance(value, float) and value.is_integer() else value
        if isinstance(value, str):
            if len(value) > MAX_VALUE_TEXT or "\n" in value:
                raise ConfigError("config strings must be one line of at most 200 characters")
            return value
        if isinstance(value, dict):
            if not all(isinstance(k, str) and len(k) <= MAX_VALUE_TEXT and "\n" not in k
                       for k in value):
                raise ConfigError("config keys must be short strings")
            return {k: walk(v, depth + 1) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            items = [walk(v, depth + 1) for v in value]
            numeric = sum(isinstance(v, (int, float)) and not isinstance(v, bool) for v in items)
            if len(items) > MAX_LIST or numeric > MAX_NUMBER_LIST:
                raise ConfigError("config lists are too long: parameters only, no data or series")
            return items
        raise ConfigError(f"config holds a {type(value).__name__}: parameters only, no data")

    out = walk(config, 0)
    if numbers > MAX_NUMBERS:
        raise ConfigError("config holds too many numbers: parameters only, no data or series")
    return out


def revisions(data):
    """``{dataset: revision}``; None means not known yet."""
    if data is None:
        return None
    ok = isinstance(data, dict) and len(data) <= MAX_DATASETS and all(
        isinstance(name, str) and DATASET.match(name)
        and isinstance(revision, str) and REVISION.match(revision)
        for name, revision in data.items())
    if not ok:
        raise ConfigError(f"data must map at most {MAX_DATASETS} dataset names to revision "
                          "identifiers (no spaces)")
    return dict(data)
