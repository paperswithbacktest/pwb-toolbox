"""Commit, sub-folder and code fingerprint of the project a config file belongs to."""

import fnmatch
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

from .errors import ConfigError, DirtyTree

# What the fingerprint covers: code and configuration. Outputs committed next to them (CSV,
# JSON, parquet, images, reports) do not change it.
CODE_SUFFIXES = (".py", ".pyi", ".pyx", ".pxd", ".ipynb", ".r", ".jl", ".sql", ".sh", ".rs",
                 ".c", ".cc", ".cpp", ".h", ".hpp", ".java", ".scala",
                 ".js", ".m", ".yml", ".yaml", ".toml", ".ini", ".cfg")


def is_code(path) -> bool:
    name = path.rsplit("/", 1)[-1].lower()
    return (name.endswith(CODE_SUFFIXES) or name == "makefile"
            or (name.startswith("requirements") and name.endswith(".txt")))


def covered(relative, patterns=None) -> bool:
    """Whether the fingerprint takes a file, given its path in the project's sub-folder and the
    ``include`` and ``exclude`` patterns of registry.yml (``*`` also matches ``/``)."""
    patterns = patterns or {}

    def matches(key):
        return any(fnmatch.fnmatchcase(relative, pattern) for pattern in patterns.get(key, ()))

    return (is_code(relative) or matches("include")) and not matches("exclude")


def _git(cwd, *args) -> str:
    env = {k: v for k, v in os.environ.items() if k not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE")}
    done = subprocess.run(["git", "--no-optional-locks", "-C", str(cwd), *args],
                          capture_output=True, env=env)
    if done.returncode:
        raise ConfigError(f"git {args[0]} failed: {done.stderr.decode(errors='replace').strip()}")
    return done.stdout.decode("utf-8", errors="surrogateescape")


def locate(config_path):
    """(repository root, project sub-folder relative to it, '' at the root)."""
    project = Path(config_path).resolve().parent.parent
    root = Path(_git(project, "rev-parse", "--show-toplevel").rstrip("\n")).resolve()
    # Asked to git: comparing the two paths fails when their letter case differs (macOS).
    return root, _git(project, "rev-parse", "--show-prefix").rstrip("\n").rstrip("/")


def changes(root) -> list:
    """(status, path) of every modified or untracked, non-ignored file."""
    fields = _git(root, "status", "--porcelain", "-z", "--untracked-files=all",
                  "--ignore-submodules=none", "--no-renames").split("\0")
    return [(f[:2], f[3:]) for f in fields if f]


def require_clean(root, outputs_allowed=False, sub="", patterns=None) -> None:
    """Refuse a modified tree. After a run, new files the fingerprint would not take (outputs)
    are tolerated."""
    prefix = f"{sub}/" if sub else ""

    def output(status, path):
        relative = path[len(prefix):] if path.startswith(prefix) else None
        return status == "??" and not (is_code(path) if relative is None
                                       else covered(relative, patterns))

    dirty = [path for status, path in changes(root)
             if not (outputs_allowed and output(status, path))]
    if dirty:
        raise DirtyTree("working tree is modified, commit first: " + ", ".join(dirty[:5]))


def head(root) -> str:
    return _git(root, "rev-parse", "HEAD").strip()


def _notebook(root, blob) -> str:
    """Hash of a notebook's code cells: running it again (outputs, counters) changes nothing."""
    try:
        cells = json.loads(_git(root, "cat-file", "blob", blob))["cells"]
        code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    except (ValueError, KeyError, TypeError):
        return blob
    return hashlib.sha256(json.dumps(code).encode()).hexdigest()


def fingerprint(root, sub, patterns=None) -> str:
    """Hash of the committed code and configuration files under ``sub`` (``covered``, and
    submodules), ``.pwb/`` excluded, independent of the location of ``sub``."""
    listing = _git(root, "ls-tree", "-r", "-z", "--full-tree", "HEAD", *(["--", sub] if sub else []))
    digest = hashlib.sha256()
    for entry in filter(None, listing.split("\0")):
        meta, path = entry.split("\t", 1)
        relative = path[len(sub) + 1:] if sub else path
        _, kind, blob = meta.split()
        if ".pwb" in relative.split("/")[:-1] or not (kind == "commit" or covered(relative, patterns)):
            continue
        if relative.lower().endswith(".ipynb"):
            blob = _notebook(root, blob)
        digest.update(f"{blob}\t{relative}\0".encode("utf-8", errors="surrogateescape"))
    return digest.hexdigest()


def repo_name(root) -> str:
    """``owner/repo`` for a GitHub origin, else the folder name. Never a URL or a path."""
    try:
        url = _git(root, "config", "--get", "remote.origin.url").strip()
    except ConfigError:
        url = ""
    match = re.search(r"(?:^|@|//)github\.com[:/]+([\w.-]+)/([\w.-]+?)(?:\.git)?/?$", url)
    return f"{match[1]}/{match[2]}" if match else Path(root).name
