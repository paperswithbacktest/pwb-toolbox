"""What would be sent to the site, written to ``outbox/``. Nothing is sent.

Payloads are built field by field from a whitelist: a journal entry is never copied, so local
paths, settings and series cannot slip in.
"""

import json
import re
from pathlib import Path

from . import journal

MASKED = "masked"
# Absolute, home-relative, Windows and file:// paths inside free text.
PATH = re.compile(r"""(?:file:)?(?<![\w.])(?:~|[A-Za-z]:)?[/\\](?=[\w.~-])[^\s'"<>,;()\[\]]*""")


def scrub(value, known=()):
    if isinstance(value, str):
        for prefix in known:
            # Known folders first: their names may hold spaces.
            value = re.sub(re.escape(prefix) + r"""[^\s'"<>,;()\[\]]*""", "<path>", value)
        return PATH.sub("<path>", value)
    if isinstance(value, dict):
        return {scrub(k, known): scrub(v, known) for k, v in value.items()}
    if isinstance(value, list):
        return [scrub(v, known) for v in value]
    return value


def declaration(entry: dict) -> dict:
    send = entry["settings"]["send"]
    return {
        "type": "declaration",
        "run_id": entry["run_id"],
        "name": entry["name"],
        "project": entry["project"],
        "why": entry["why"],
        "fails_if": entry["fails_if"],
        "declared_at": entry["declared_at"],
        "clock": entry["clock"],
        "commit": entry["commit"],
        "code_fingerprint": entry["code_fingerprint"],
        "data": entry["data"],
        "config": entry["config"] if send["config"] else MASKED,
        "repo": entry["repo"] if send["repo_name"] else MASKED,
        "subfolder": entry["subfolder"] if send["subfolder"] else MASKED,
        "duplicate_of": entry["duplicate_of"],
    }


def result(declared: dict, entry: dict) -> dict:
    out = {"type": "result", "run_id": entry["run_id"], "logged_at": entry["logged_at"],
           "clock": entry["clock"], "data": entry["data"], "duplicate_of": entry["duplicate_of"]}
    if not declared["settings"]["send"]["metrics"]:
        return dict(out, metrics=MASKED)
    book = {k: entry["book"][k] for k in
            ("status", "reason", "months", "alpha_annual", "beta", "alpha_t", "correlation")
            if k in entry["book"]}
    nearest = {k: entry["nearest"][k] for k in
               ("status", "reason", "months", "correlation", "name", "compared_runs", "other_runs")
               if k in entry["nearest"]}
    if "reason" in book:
        book["reason"] = book["reason"].split(":")[0]  # the book's name stays local
    return dict(out, metrics=entry["metrics"], book=book, nearest=nearest,
                dsr=entry["dsr"], trials=entry["trials"])


def write(payload: dict, known=()) -> Path:
    path = journal.home() / "outbox" / f"{payload['run_id']}.{payload['type']}.json"
    body = json.dumps(scrub(payload, known), indent=2, sort_keys=True, ensure_ascii=False,
                      allow_nan=False)
    journal.write_atomic(path, (body + "\n").encode())
    return path
