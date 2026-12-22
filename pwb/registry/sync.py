"""Send the payloads of ``outbox/`` to Papers With Backtest.

The body of each request is the outbox file, byte for byte. A file that was accepted is noted in
``sent/``; nothing is ever removed, so anything that failed is tried again at the next push.
The API key is read from ``PWB_API_KEY`` and only ever put in the ``x-api-key`` header.
"""

import json
import os
import re
import urllib.error
import urllib.request
import warnings
from urllib.parse import urlsplit

from . import journal
from .errors import RegistryError, SyncWarning

DEFAULT_URL = "https://paperswithbacktest.com"
ENDPOINT = "/api/v1/me/registry/runs"
NAME = re.compile(r"([0-9a-f]{12})\.(declaration|result|verdict|question|check-[a-z]+)\.json\Z")
KEY = re.compile(r"[\x21-\x7e]{1,200}\Z")
# The site accepts a result after its declaration, a verdict or a check after its result.
ORDER = ("declaration", "result", "verdict", "check", "question")
# A refusal of this file alone: the others can still go. Any other failure stops the push.
FILE_REFUSALS = (400, 409, 413, 422)
TIMEOUT = 20
# A backtest must not wait on the network: short, and a few files at most per declaration or log.
AUTO_TIMEOUT = 5
AUTO_LIMIT = 20


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):  # a redirect would carry the key elsewhere
        return None


def _open(request, timeout):
    return urllib.request.build_opener(_NoRedirect).open(request, timeout=timeout)


def endpoint() -> str:
    """``PWB_API_URL`` (default: the site), HTTPS only."""
    base = (os.environ.get("PWB_API_URL") or DEFAULT_URL).rstrip("/")
    parts = urlsplit(base)
    if parts.scheme != "https" or not parts.hostname or parts.username or parts.password \
            or parts.query or parts.fragment:
        raise RegistryError("PWB_API_URL must be an https:// address")
    return base + ENDPOINT


def _key() -> str:
    key = (os.environ.get("PWB_API_KEY") or "").strip()
    if not key:
        raise RegistryError("PWB_API_KEY is not set: nothing was sent")
    if not KEY.match(key):
        raise RegistryError("PWB_API_KEY is not a valid key: nothing was sent")
    return key


def _post(url, key, body, timeout):
    """(status, message); status None when the site could not be reached."""
    request = urllib.request.Request(url, data=body, method="POST", headers={
        "Content-Type": "application/json", "x-api-key": key,
        "User-Agent": "paperswithbacktest-registry"})
    try:
        with _open(request, timeout) as response:
            status = response.status
            response.read(4096)
            return status, ""
    except urllib.error.HTTPError as error:
        try:
            message = str(json.loads(error.read(4096))["error"])
        except Exception:
            message = ""
        message = " ".join(message.replace(key, "***").split())[:200]
        if error.code == 401 or message == "Forbidden":
            message = "the API key was refused (use your account's main key)"
        return error.code, message
    except Exception as error:  # the text of an exception may quote headers: its type is enough
        return None, f"could not reach the site ({type(error).__name__})"


def _marker(name, kind="sent"):
    return journal.location() / kind / name


def _noted(name, kind, digest, url) -> bool:
    path = _marker(name, kind)
    try:
        note = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return False
    return note.get("sha256") == digest and note.get("url") == url


def _pending(url, run_ids):
    """(name, run id, type, body) of the files not sent yet: declarations, results, verdicts."""
    outbox = journal.location() / "outbox"
    found = []
    for path in outbox.glob("*.json") if outbox.is_dir() else ():
        match = NAME.match(path.name)
        if not match or (run_ids is not None and match[1] not in run_ids):
            continue
        body = path.read_bytes()
        if _noted(path.name, "sent", journal.sha256(body), url):
            continue
        try:
            payload = json.loads(body)
            date = str(payload.get("declared_at") or payload.get("logged_at")
                       or payload.get("recorded_at"))
        except (ValueError, AttributeError):
            date = ""
        rank = ORDER.index("check" if match[2].startswith("check-") else match[2])
        found.append((rank, date, path.name, match[1], match[2], body))
    return [item[2:] for item in sorted(found)]


def push(run_ids=None, *, timeout=TIMEOUT, limit=None, retry_refused=True) -> dict:
    """Send what has not been sent. ``run_ids`` restricts to these runs.

    Returns ``{"sent": [names], "failed": {name: reason}, "pending": count}``. Raises
    ``RegistryError`` only when nothing can be tried (no key, address not HTTPS).
    """
    url, key = endpoint(), _key()
    sent, failed, blocked = [], {}, set()
    files = _pending(url, None if run_ids is None else set(run_ids))
    if not retry_refused:
        refused = [f for f in files if _noted(f[0], "refused", journal.sha256(f[3]), url)]
        # A refused file holds back the ones of its run that come after it.
        blocked = {run_id for _, run_id, _, _ in refused}
        files = [f for f in files if f not in refused]
    attempts = 0
    for name, run_id, kind, body in files:
        if run_id in blocked:
            continue
        if limit is not None and attempts >= limit:
            break
        attempts += 1
        status, message = _post(url, key, body, timeout)
        note = journal.canonical({"sha256": journal.sha256(body), "url": url}).encode()
        if status in (200, 201):
            journal.write_atomic(_marker(name), note)
            sent.append(name)
            continue
        failed[name] = f"HTTP {status}: {message}" if status else message
        blocked.add(run_id)
        if status in FILE_REFUSALS:
            journal.write_atomic(_marker(name, "refused"), note)
        else:
            break
    return {"sent": sent, "failed": failed,
            "pending": len(_pending(url, None if run_ids is None else set(run_ids)))}


def auto(run_id, declarations) -> None:
    """After a declaration or a result of a project with ``sync: yes``. Never raises.

    Sends this run, and what is still waiting for the other runs declared with ``sync: yes``.
    """
    try:
        from . import qa  # here: it imports this module
        wanted = {i for i, d in declarations.items() if d["settings"].get("sync")} | {run_id}
        wanted |= {q["question_id"] for q in qa.questions() if q["settings"].get("sync")}
        report = push(wanted, timeout=AUTO_TIMEOUT, limit=AUTO_LIMIT, retry_refused=False)
        problem = next(iter(report["failed"].values()), None)
    except RegistryError as error:
        problem = str(error)
    except Exception as error:  # sending must never break a backtest
        problem = type(error).__name__
    if problem:
        warnings.warn(f"not sent to the site: {problem}. Kept in the outbox; "
                      f"`python -m pwb.registry push` retries", SyncWarning, stacklevel=3)
