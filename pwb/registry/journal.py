"""Account-wide append-only journal and local series, under ``PWB_HOME`` (default ``~/.pwb``)."""

import contextlib
import fcntl
import hashlib
import json
import os
import tempfile
import warnings
from pathlib import Path

import pandas as pd

from .errors import JournalError, JournalWarning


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


def _split_lines() -> tuple:
    """(complete lines, unterminated tail)."""
    path = location() / "journal.jsonl"
    content = path.read_bytes() if path.exists() else b""
    *lines, tail = content.split(b"\n")
    return lines, tail


def _check_head(lines) -> int:
    """``journal.head`` holds a length of the journal and the hash of the line ending there,
    which the chain alone cannot check: a truncated journal or an edited last line is refused.
    A head behind the journal (its writes failed) is fine as long as that line is unchanged.
    Returns the number of lines the head vouches for."""
    path = location() / "journal.head"
    if not path.exists():
        if len(lines) > 1:
            raise JournalError(f"{path} is missing")
        return 0
    try:
        head = json.loads(path.read_bytes())
        count, digest = int(head["count"]), head["sha256"]
    except (ValueError, KeyError, TypeError):
        raise JournalError(f"{path} is not readable") from None
    if not 0 <= count <= len(lines) or (count and sha256(lines[count - 1]) != digest):
        raise JournalError("the journal does not match its head: lines were removed or edited")
    return count


def _write_head(count, digest) -> None:
    write_atomic(home() / "journal.head",
                 canonical({"count": count, "sha256": digest}).encode())


def _set_aside(tail) -> None:
    """Move an unterminated last line, left by an interrupted write, to a file of its own."""
    fd, target = tempfile.mkstemp(dir=home(), prefix="journal.partial-")
    with os.fdopen(fd, "wb") as handle:
        handle.write(tail)
        handle.flush()
        os.fsync(handle.fileno())
    path = home() / "journal.jsonl"
    os.truncate(path, path.stat().st_size - len(tail))
    warnings.warn(f"the journal ended with an incomplete line, moved to {target}",
                  JournalWarning, stacklevel=2)


def read() -> list:
    """All entries, checking the hash chain and its head. Call under ``lock()``."""
    entries, previous = [], None
    lines, tail = _split_lines()
    for number, raw in enumerate(lines, 1):
        try:
            entry = json.loads(raw)
        except ValueError:
            raise JournalError(f"journal line {number} is not JSON") from None
        if entry.get("prev_sha256") != previous:
            raise JournalError(f"journal chain broken at line {number}: a past entry was edited")
        previous = sha256(raw)
        entries.append(entry)
    count = _check_head(lines)
    if tail:  # only once the complete lines are known to be all there
        _set_aside(tail)
    if count < len(lines):
        with contextlib.suppress(OSError):  # the next append writes it anyway
            _write_head(len(lines), previous)
    return entries


def snapshot() -> list:
    """All entries, for readers: nothing is created when there is no journal yet."""
    if not any((location() / name).exists() for name in ("journal.jsonl", "journal.head")):
        return []
    with lock():
        return read()


def append(entry: dict) -> None:
    """Append one entry. Call under ``lock()``, after ``read()``."""
    lines, _ = _split_lines()
    if not lines and not (location() / "journal.head").exists():
        _write_head(0, None)  # so that a journal never exists without a head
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
    _write_head(len(lines) + 1, sha256(line))


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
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
