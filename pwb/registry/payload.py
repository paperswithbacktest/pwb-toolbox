"""What is sent to the site, written to ``outbox/`` (``sync`` does the sending).

Payloads are built field by field from a whitelist: a journal entry is never copied, so local
paths, settings and series cannot slip in. ``why`` and ``fails_if`` are never sent: they say what
the idea is; questions (``qa.py``) only with ``send: {questions: yes}``. Run names are sent as written, unless ``send: {names: no}``.
"""

import json
import re
from pathlib import Path

from . import journal

MASKED = "masked"
MAX_KEYS = 32
MAX_STRING = 100
KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]{0,63}\Z")


def _scalar(value) -> bool:
    if value is None or isinstance(value, (bool, int, float)):
        return True
    return isinstance(value, str) and len(value) <= MAX_STRING and value.splitlines() in ([], [value])


def config(params: dict):
    """Scalar parameters only. Too many keys, or keys that are not names, mask it all."""
    if len(params) > MAX_KEYS or not all(KEY.match(key) for key in params):
        return MASKED
    return {key: value if _scalar(value) else MASKED for key, value in params.items()}


def declaration(entry: dict) -> dict:
    send = entry["settings"]["send"]
    return {
        "type": "declaration",
        "run_id": entry["run_id"],
        "name": entry["name"] if send.get("names", True) else MASKED,
        "project": entry["project"],
        "why": MASKED,
        "fails_if": MASKED,
        "declared_at": entry["declared_at"],
        "clock": entry["clock"],
        "commit": entry["commit"],
        "code_fingerprint": entry["code_fingerprint"],
        "data": entry["data"],
        "config": config(entry["config"]) if send["config"] else MASKED,
        "repo": entry["repo"] if send["repo_name"] else MASKED,
        "subfolder": entry["subfolder"] if send["subfolder"] else MASKED,
        "duplicate_of": entry["duplicate_of"],
        # Runs declared before 0.2.20 name no question: the site no longer takes them.
        **{k: entry[k] for k in ("question_id", "no_question") if k in entry},
    }


def result(declared: dict, entry: dict, nearest_named=False) -> dict:
    """``nearest_named``: the nearest run's own settings let its name be sent."""
    send = declared["settings"]["send"]
    out = {"type": "result", "run_id": entry["run_id"], "logged_at": entry["logged_at"],
           "clock": entry["clock"], "data": entry["data"], "duplicate_of": entry["duplicate_of"]}
    if entry.get("verdict"):  # a value of a closed list: sent whatever ``send`` says
        out["verdict"] = entry["verdict"]
    if not send["metrics"]:
        return dict(out, metrics=MASKED)
    book = {k: entry["book"][k] for k in
            ("status", "reason", "months", "alpha_annual", "beta", "alpha_t", "correlation")
            if k in entry["book"]}
    keys = ["status", "reason", "months", "correlation", "compared_runs", "other_runs"]
    if send.get("names", True) and nearest_named:
        keys.append("name")
    nearest = {k: entry["nearest"][k] for k in keys if k in entry["nearest"]}
    if "reason" in book:
        book["reason"] = book["reason"].split(":")[0]  # the book's name stays local
    out.update(metrics=entry["metrics"], book=book, nearest=nearest,
               dsr=entry["dsr"], trials=entry["trials"])
    if entry.get("stress"):
        out["stress"] = entry["stress"]
    if send.get("series", False) and entry.get("series"):  # monthly returns, only on request
        out["series"] = entry["series"]
    return out


def check(entry: dict) -> dict:
    return {key: entry[key] for key in ("type", "run_id", "gate", "passed", "recorded_at", "clock")}


def verdict(entry: dict) -> dict:
    """A verdict added after the results: it cannot carry anything else."""
    return {"type": "verdict", "run_id": entry["run_id"], "verdict": entry["verdict"],
            "recorded_at": entry["recorded_at"], "clock": entry["clock"]}


def write(payload: dict) -> Path:
    kind = payload["type"] if payload["type"] != "check" else f"check-{payload['gate']}"
    ident = payload["question_id" if kind == "question" else "run_id"]
    path = journal.home() / "outbox" / f"{ident}.{kind}.json"
    body = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
    journal.write_atomic(path, (body + "\n").encode())
    return path
