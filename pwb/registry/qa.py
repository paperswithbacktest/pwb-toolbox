"""Questions, their sub-questions and the runs that answer them.

Each change appends the whole question to the journal; the last one wins. Nothing of it leaves
the machine unless ``send: {questions: yes}``: the words say what the idea is.
"""

import json
import os
import urllib.request
import uuid

from . import api, config as cfg, journal, payload, sync
from .errors import ConfigError, RegistryError

#: The statuses of a question; "frozen" is shown "Frozen", "ko" is given up.
STATUSES = ("not_started", "frozen", "in_progress", "ko", "done")
MAX_ITEMS = 50


def _line(value, what, limit) -> str:
    value = cfg.text(value, what)
    if len(value) > limit:
        raise ConfigError(f"{what} is longer than {limit} characters")
    return value


def _status(value) -> str:
    if value not in STATUSES:
        raise ConfigError(f"status must be one of {', '.join(STATUSES)}: {value!r}")
    return value


def _latest(entries) -> dict:
    return {e["question_id"]: e for e in entries if e.get("type") == "question"}


def questions() -> list:
    """The questions of the account, in the order they were opened."""
    return list(_latest(journal.snapshot()).values())


def _entry(question_id) -> dict:
    found = _latest(journal.read()).get(question_id)
    if not found:
        raise RegistryError(f"no question {question_id}")
    return found


def _payload(entry, entries) -> dict:
    """What is sent: the whole question, with each run's DSR over all the trials so far."""
    send = entry["settings"]["send"]
    history = api.history()
    # Of every run whose own metrics may be sent: the site cannot recompute a figure
    # over all the trials, and the one logged with a run ages as trials are added.
    declared = {e["run_id"]: e for e in entries if e.get("type") == "declaration"}
    dsr = {}
    for r in history["runs"]:
        value = (r.get("dsr_account_now") or {}).get("value")
        if value is not None and declared[r["run_id"]]["settings"]["send"]["metrics"]:
            dsr[r["run_id"]] = value
    items = []
    for item in entry["items"]:
        out = dict(item)
        if send["metrics"] and item.get("run_id") in dsr:
            out["dsr"] = dsr[item["run_id"]]
        items.append(out)
    return {
        "type": "question", "question_id": entry["question_id"], "title": entry["title"],
        "status": entry["status"], "status_rev": entry["status_rev"],
        # Grows with the journal, so the site keeps the latest and ignores a late one.
        "revision": len(entries), "conclusion": entry["conclusion"],
        "trials": history["trials"], "items": items, "updated_at": entry["updated_at"],
        "account_dsr": dict(list(dsr.items())[-2000:]) if send["metrics"] else {},
        "clock": "local",
    }


def publish(ids=None) -> list:
    """Rewrite the outbox file of the questions that may be sent; returns their ids."""
    entries = journal.snapshot()
    written = []
    for question_id, entry in _latest(entries).items():
        if entry["settings"]["send"].get("questions") and (ids is None or question_id in ids):
            payload.write(_payload(entry, entries))
            written.append(question_id)
    return written


def _send(entry) -> None:
    """Write, and send if the project syncs, what was just journaled."""
    if publish({entry["question_id"]}) and entry["settings"].get("sync"):
        sync.auto(entry["question_id"], {})


class Question:
    def __init__(self, question_id):
        self.id = question_id

    @property
    def data(self) -> dict:
        return _entry(self.id)

    def _change(self, edit) -> "Question":
        with journal.lock():  # read and write together: several agents may work at once
            journal.read()
            entry = dict(_entry(self.id))
            entry["items"] = [dict(item) for item in entry["items"]]
            edit(entry)
            entry["updated_at"] = api._now()
            journal.append(entry)
        _send(entry)
        return self

    def ask(self, text, *, answer=None, run=None) -> int:
        """Add a sub-question; returns its number (from 1)."""
        item = {"text": _line(text, "text", 200)}
        run = _declared(run)

        def edit(entry):
            if len(entry["items"]) >= MAX_ITEMS:
                raise ConfigError(f"a question holds at most {MAX_ITEMS} sub-questions")
            entry["items"].append(item)
            _fill(entry, item, answer, run)

        self._change(edit)
        return len(self.data["items"])

    def answer(self, number, answer=None, *, run=None) -> "Question":
        """Answer sub-question ``number``: a short sentence, a run (id or ``Run``), or both."""
        run = _declared(run)

        def edit(entry):
            if not 1 <= number <= len(entry["items"]):
                raise RegistryError(f"question {self.id} has no sub-question {number}")
            _fill(entry, entry["items"][number - 1], answer, run)

        return self._change(edit)

    def set_status(self, status, conclusion=None) -> "Question":
        _status(status)

        def edit(entry):
            entry["status"] = status
            entry["status_rev"] += 1
            entry.pop("by_hand", None)
            if conclusion is not None:
                entry["conclusion"] = _line(conclusion, "conclusion", 500)

        return self._change(edit)

    def close(self, conclusion) -> "Question":
        """Done, with what was concluded."""
        return self.set_status("done", _line(conclusion, "conclusion", 500))


def _declared(run):
    """The id of ``run`` (an id or a ``Run``), checked before the journal is locked."""
    if run is None:
        return None
    run_id = getattr(run, "id", run)
    if not any(e.get("type") == "declaration" and e["run_id"] == run_id for e in journal.snapshot()):
        raise RegistryError(f"run {run_id} was never declared")
    return run_id


def _fill(entry, item, answer, run_id) -> None:
    if answer is not None:
        item["answer"] = _line(answer, "answer", 300)
    if run_id is None:
        return
    item["run_id"] = run_id
    # A first run starts the question, unless someone chose its status.
    if entry["status"] == "not_started" and entry["status_rev"] == 0 and not entry.get("by_hand"):
        entry["status"] = "in_progress"


def question(title, *, status=None, path=None) -> Question:
    """Open a question. ``path`` is where the search for ``.pwb/registry.yml`` starts."""
    settings = cfg.load(cfg.find(path))
    question_id = uuid.uuid4().hex[:12]
    now = api._now()
    entry = {
        "type": "question", "question_id": question_id, "title": _line(title, "title", 200),
        "status": "not_started" if status is None else _status(status),
        "status_rev": 0 if status is None else 1, "conclusion": None, "items": [],
        "project": settings["project"], "settings": settings, "opened_at": now,
        "updated_at": now, "clock": "local",
    }
    with journal.lock():
        journal.read()
        journal.append(entry)
    _send(entry)
    return Question(question_id)


def open_question(question_id) -> Question:
    _entry(question_id)
    return Question(question_id)


def pull(*, timeout=sync.AUTO_TIMEOUT) -> int:
    """Take over the statuses chosen by hand on the site; returns how many changed."""
    request = urllib.request.Request(sync.endpoint() + "?limit=1", headers={
        "x-api-key": sync._key(), "User-Agent": "paperswithbacktest-registry"})
    try:
        with sync._open(request, timeout) as response:
            found = json.loads(response.read(1024 * 1024)).get("questions", [])
    except Exception as error:  # the text of an exception may quote headers: its type is enough
        raise RegistryError(f"could not read the site ({type(error).__name__})") from None
    changed = 0
    with journal.lock():
        latest = _latest(journal.read())
        for row in found:
            entry = latest.get(row.get("question_id"))
            if entry and row.get("status_by_hand") and row.get("status") in STATUSES \
                    and row["status"] != entry["status"]:
                # Not a setting of ours: status_rev stays, so that a push never sends it
                # back over a later change made on the site.
                journal.append(dict(entry, status=row["status"], by_hand=True, updated_at=api._now()))
                changed += 1
    return changed


def pull_quietly() -> None:
    """Before listing: only when something is sent and a key is at hand. Never raises."""
    if os.environ.get("PWB_API_KEY") and any(
            q["settings"].get("sync") and q["settings"]["send"].get("questions") for q in questions()):
        try:
            pull()
        except RegistryError:
            pass
