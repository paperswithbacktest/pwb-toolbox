"""Account-wide append-only journal and local series, under ``PWB_HOME`` (default ``~/.pwb``)."""

import contextlib
import fcntl
import hashlib
import json
import os
import tempfile
from pathlib import Path

import pandas as pd

from .errors import JournalError


def location() -> Path:
    return Path(os.environ.get("PWB_HOME") or Path.home() / ".pwb").expanduser().resolve()


def home() -> Path:
    path = location()
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    return path


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@contextlib.contextmanager
def lock():
    """Exclusive lock shared by every process of the account (POSIX)."""
    with open(home() / "journal.lock", "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _raw_lines() -> list:
    path = location() / "journal.jsonl"
    if not path.exists():
        return []
    content = path.read_bytes()
    if content and not content.endswith(b"\n"):
        raise JournalError(f"{path} ends with an incomplete line")
    return content.split(b"\n")[:-1]


def _check_head(lines) -> None:
    """``journal.head`` holds the length of the journal and the hash of its last line, which the
    chain alone cannot check: a truncated journal or an edited last line is refused. One line
    more than the head is an append interrupted before the head was written."""
    path = location() / "journal.head"
    if not path.exists():
        if len(lines) > 1:
            raise JournalError(f"{path} is missing")
        return
    try:
        head = json.loads(path.read_bytes())
        count, digest = int(head["count"]), head["sha256"]
    except (ValueError, KeyError, TypeError):
        raise JournalError(f"{path} is not readable") from None
    if not 1 <= count <= len(lines) <= count + 1 or sha256(lines[count - 1]) != digest:
        raise JournalError("the journal does not match its head: lines were removed or edited")


def read() -> list:
    """All entries, checking the hash chain and its head. Call under ``lock()``."""
    entries, previous = [], None
    lines = _raw_lines()
    for number, raw in enumerate(lines, 1):
        try:
            entry = json.loads(raw)
        except ValueError:
            raise JournalError(f"journal line {number} is not JSON") from None
        if entry.get("prev_sha256") != previous:
            raise JournalError(f"journal chain broken at line {number}: a past entry was edited")
        previous = sha256(raw)
        entries.append(entry)
    _check_head(lines)
    return entries


def snapshot() -> list:
    """All entries, for readers: nothing is created when there is no journal yet."""
    if not any((location() / name).exists() for name in ("journal.jsonl", "journal.head")):
        return []
    with lock():
        return read()


def append(entry: dict) -> None:
    """Append one entry. Call under ``lock()``, after ``read()``."""
    lines = _raw_lines()
    entry = dict(entry, prev_sha256=sha256(lines[-1]) if lines else None)
    line = canonical(entry).encode()
    data = line + b"\n"
    fd = os.open(home() / "journal.jsonl", os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        while data:
            data = data[os.write(fd, data):]
        os.fsync(fd)
    finally:
        os.close(fd)
    write_atomic(home() / "journal.head",
                 canonical({"count": len(lines) + 1, "sha256": sha256(line)}).encode())


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
    os.replace(tmp, path)


def encode_series(series: pd.Series) -> bytes:
    lines = ["date,return"] + [f"{d.isoformat()},{float(v)!r}" for d, v in series.items()]
    return ("\n".join(lines) + "\n").encode()


def decode_series(data: bytes) -> pd.Series:
    rows = [line.split(",") for line in data.decode().splitlines()[1:]]
    return pd.Series([float(v) for _, v in rows], index=pd.to_datetime([d for d, _ in rows], format="ISO8601"))


def load_series(path: Path, digest=None):
    """The series, or None when absent or not the one that was recorded."""
    if not path.is_file():
        return None
    data = path.read_bytes()
    if digest is not None and sha256(data) != digest:
        return None
    return decode_series(data)
