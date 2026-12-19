"""Commit, sub-folder and code fingerprint of the project a config file belongs to."""

import hashlib
import os
import re
import subprocess
from pathlib import Path

from .errors import ConfigError, DirtyTree

CODE_SUFFIXES = (".py", ".ipynb")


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
    sub = project.relative_to(root).as_posix()
    return root, "" if sub == "." else sub


def changes(root) -> list:
    """(status, path) of every modified or untracked, non-ignored file."""
    fields = _git(root, "status", "--porcelain", "-z", "--untracked-files=all",
                  "--ignore-submodules=none", "--no-renames").split("\0")
    return [(f[:2], f[3:]) for f in fields if f]


def require_clean(root, outputs_allowed=False) -> None:
    """Refuse a modified tree. After a run, new non-code files (outputs) are tolerated."""
    dirty = [path for status, path in changes(root)
             if not (outputs_allowed and status == "??" and not path.endswith(CODE_SUFFIXES))]
    if dirty:
        raise DirtyTree("working tree is modified, commit first: " + ", ".join(dirty[:5]))


def head(root) -> str:
    return _git(root, "rev-parse", "HEAD").strip()


def fingerprint(root, sub) -> str:
    """Hash of the committed files under ``sub``, ``.pwb/`` excluded, independent of its location."""
    listing = _git(root, "ls-tree", "-r", "-z", "--full-tree", "HEAD", *(["--", sub] if sub else []))
    digest = hashlib.sha256()
    for entry in filter(None, listing.split("\0")):
        meta, path = entry.split("\t", 1)
        relative = path[len(sub) + 1:] if sub else path
        if ".pwb" not in relative.split("/")[:-1]:
            digest.update(f"{meta}\t{relative}\0".encode("utf-8", errors="surrogateescape"))
    return digest.hexdigest()


def repo_name(root) -> str:
    """``owner/repo`` for a GitHub origin, else the folder name. Never a URL or a path."""
    try:
        url = _git(root, "config", "--get", "remote.origin.url").strip()
    except ConfigError:
        url = ""
    match = re.search(r"(?:^|@|//)github\.com[:/]+([\w.-]+)/([\w.-]+?)(?:\.git)?/?$", url)
    return f"{match[1]}/{match[2]}" if match else Path(root).name
