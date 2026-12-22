"""``init`` declares a run in the journal; ``Run.log`` only accepts results for a declared run."""

import uuid
import warnings
from datetime import datetime, timezone
from pathlib import Path

from . import config as cfg
from . import gitinfo, journal, payload, stats, sync
from .errors import ConfigError, DuplicateRun, DuplicateRunWarning, RegistryError


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _split(entries):
    declarations = {e["run_id"]: e for e in entries if e.get("type") == "declaration"}
    results = {e["run_id"]: e for e in entries if e.get("type") == "result"}
    return declarations, results


def _same(a, b) -> bool:
    return (a["code_fingerprint"] == b["code_fingerprint"]
            and journal.canonical(a["config"]) == journal.canonical(b["config"]))


def _dispersion(entries):
    """What the Deflated Sharpe ratios are computed with, from the journal replayed in order.

    The points are the first result of each distinct configuration (code and config, whatever
    the data revisions) or series: a rerun counts as a trial, never as a point. ``peaks`` holds
    the highest bar held after any logged run, for the raw and the hedged returns. The trials of
    such a state go up to the latest declared run logged so far, so that declaring a sweep
    before logging it does not count the whole sweep against its first two results.
    """
    declarations, order, seen, trials = {}, {}, set(), 0
    points = {"moments": [], "alpha_moments": []}
    peaks = dict.fromkeys(points, 0.0)

    for e in entries:
        if e.get("type") == "declaration":
            declarations[e["run_id"]] = e
            order[e["run_id"]] = len(declarations)
            continue
        if e.get("type") != "result":  # a verdict, or a type of a later version
            continue
        trials = max(trials, order[e["run_id"]])
        if e["moments"]:
            keys = _keys(declarations[e["run_id"]], e["series_sha256"])
            if not keys & seen:
                for field, sharpes in points.items():
                    if e[field]:
                        sharpes.append(e[field]["sharpe"])
            seen |= keys
        for field, sharpes in points.items():
            peaks[field] = max(peaks[field], stats.bar(sharpes, trials))
    return points, peaks


def _keys(declared, series_sha256) -> set:
    return {(declared["code_fingerprint"], journal.canonical(declared["config"])), series_sha256}


def _series_path(run_id) -> Path:
    return journal.home() / "series" / f"{run_id}.csv"


def _book_path(name) -> Path:
    return journal.home() / "books" / f"{cfg.name(name, 'book')}.csv"


def save_book(name, returns, *, path=None) -> Path:
    """Register, or replace, a local book series of excess returns.

    Like ``init``, needs a ``.pwb/registry.yml`` from ``path`` (default: current directory) up.
    """
    cfg.find(path)
    target = _book_path(name)
    journal.write_atomic(target, journal.encode_series(stats.clean(returns)))
    return target


def _question_of(question, no_question) -> dict:
    """The question a run answers: its id, or the explicit word that it has none."""
    from . import qa  # here: it imports this module
    if question is not None and no_question:
        raise ConfigError("question= and no_question=True exclude each other")
    if question is not None:
        question_id = getattr(question, "id", question)
        qa._entry(question_id)  # raises when the question does not exist
        return {"question_id": question_id}
    if no_question:
        return {"no_question": True}
    open_ones = [f"  {q['question_id']}  {q['title']}" for q in qa.questions()
                 if q["status"] in ("not_started", "in_progress")]
    shown = "\n" + "\n".join(open_ones[:10]) if open_ones else " none yet"
    raise ConfigError(
        "a run needs a question. Pass question=ID (command line: --question ID); open one first "
        'with registry.question("Does ...?") or `python -m pwb.registry question open "Does ...?"`.'
        f" Open questions:{shown}\n"
        "Only when the user wants a run that answers none: no_question=True (--no-question).")


def init(config, why, fails_if, *, question=None, no_question=False, data=None, name=None,
         path=None) -> "Run":
    """Declare a run before computing it, for a question (a ``Question`` or its id).

    ``no_question=True`` declares a run that answers none, which is the user's choice to make:
    the site counts it all the same. ``data`` maps dataset names to revisions (``{}`` if there
    are none). ``path`` is where the search for ``.pwb/registry.yml`` starts (default: current
    directory).
    """
    config_path = cfg.find(path)
    settings = cfg.load(config_path)
    config, data = cfg.params(config), cfg.revisions(data)
    why, fails_if = cfg.text(why, "why"), cfg.text(fails_if, "fails_if")
    asked = _question_of(question, no_question)
    if settings["on_duplicate"] == "block" and data is None:
        raise ConfigError("on_duplicate: block needs data= at init to recognise a duplicate")
    root, sub = gitinfo.locate(config_path)
    gitinfo.require_clean(root)
    run_id = uuid.uuid4().hex[:12]
    entry = {
        "type": "declaration", "run_id": run_id,
        "name": run_id if name is None else cfg.name(name, "name"),
        "project": settings["project"], "why": why, "fails_if": fails_if,
        "config": config, "data": data,
        "commit": gitinfo.head(root), "code_fingerprint": gitinfo.fingerprint(root, sub, settings["fingerprint"]),
        "repo": gitinfo.repo_name(root), "repo_root": str(root), "subfolder": sub,
        "settings": settings, "clock": "local", "duplicate_of": None, **asked,
    }
    with journal.lock():
        declarations, results = _split(journal.read())
        same = [d for d in declarations.values() if _same(d, entry)]
        # Revisions of a logged run are the ones its results were computed on.
        exact = [d for d in same if data is not None
                 and results.get(d["run_id"], d)["data"] == data]
        if exact:
            entry["duplicate_of"] = exact[0]["run_id"]
            message = (f"already tried: run {exact[0]['run_id']} has the same code, data "
                       f"revisions and config")
            if settings["on_duplicate"] == "block":
                raise DuplicateRun(message)
            warnings.warn(message, DuplicateRunWarning, stacklevel=2)
        elif data is None and same:
            warnings.warn(f"possible duplicate of run {same[0]['run_id']}: same code and config, "
                          f"data revisions not given yet", DuplicateRunWarning, stacklevel=2)
        entry["declared_at"] = _now()
        journal.append(entry)
    payload.write(payload.declaration(entry))
    if settings["sync"]:  # now, so that the site dates the declaration before any result
        sync.auto(run_id, {**declarations, run_id: entry})
    return Run(entry)


def resume(run_id) -> "Run":
    declarations, _ = _split(journal.snapshot())
    if run_id not in declarations:
        raise RegistryError(f"run {run_id} was never declared")
    return Run(declarations[run_id])


class Run:
    def __init__(self, declaration):
        self.declaration = declaration
        self.id = declaration["run_id"]
        self.result = None

    def log(self, returns, *, rf=None, data=None, verdict=None, benchmark=None,
            stress=None) -> dict:
        """Record the results of this run, once.

        ``returns``: simple returns in excess of cash, indexed by date. Pass ``rf`` (cash return
        of each period, same dates) if ``returns`` are total returns. ``data``: revisions
        actually read, when unknown or different at ``init``. ``verdict``: what you conclude
        against ``fails_if`` ("rejected", "passed" or "inconclusive"); the site shows no
        verdict you did not declare. ``benchmark``: returns of the market over the same dates.
        ``stress``: ``{name: returns}``, the same backtest rerun under worse conditions (higher
        costs, late orders). ``rf``, when given, is taken from these too.
        """
        declared = self.declaration
        if verdict is not None:
            cfg.verdict(verdict)
        def excess(values):
            out = stats.clean(values)
            if rf is None:
                return out
            cash = rf.copy()
            if getattr(cash.index, "tz", None) is not None:
                cash.index = cash.index.tz_localize(None)
            cash = cash.reindex(out.index)
            if cash.isna().any():
                raise RegistryError("rf does not cover every date of returns")
            return stats.clean(out - cash)

        series = excess(returns)
        market = None if benchmark is None else excess(benchmark)
        if stress is not None and (not isinstance(stress, dict) or len(stress) > cfg.MAX_STRESS):
            raise ConfigError(f"stress maps at most {cfg.MAX_STRESS} names to returns")
        scenarios = [stats.stressed(cfg.name(key, "stress name"), excess(value))
                     for key, value in (stress or {}).items()]
        data = cfg.revisions(data)
        root = Path(declared["repo_root"])
        patterns = declared["settings"].get("fingerprint")
        gitinfo.require_clean(root, outputs_allowed=True, sub=declared["subfolder"], patterns=patterns)
        if gitinfo.fingerprint(root, declared["subfolder"], patterns) != declared["code_fingerprint"]:
            raise RegistryError("the code changed since the declaration: declare a new run")
        encoded = journal.encode_series(series)
        settings = declared["settings"]

        with journal.lock():
            entries = journal.read()
            declarations, results = _split(entries)
            if self.id not in declarations:
                raise RegistryError(f"run {self.id} is not declared in this journal")
            if self.id in results:
                raise RegistryError(f"run {self.id} already has results: declare a new run")
            declared = declarations[self.id]
            data = declared["data"] if data is None else data

            duplicate = declared["duplicate_of"]
            if data is not None and (duplicate is None or settings["on_duplicate"] == "block"):
                duplicate = next((i for i, r in results.items()
                                  if r["data"] == data and _same(declarations[i], declared)), None)
                if duplicate:
                    if settings["on_duplicate"] == "block":
                        raise DuplicateRun(f"already tried: run {duplicate} has the same code, "
                                           f"data revisions and config")
                    warnings.warn(f"duplicate of run {duplicate}", DuplicateRunWarning, stacklevel=2)

            # Alpha against the book.
            hedged = None
            if settings["book"] is None:
                book = stats.not_compared("no book configured")
            else:
                book_series = journal.load_series(_book_path(settings["book"]))
                if book_series is None:
                    book = stats.not_compared(f"book series not found: {settings['book']}")
                else:
                    book, hedged = stats.against_book(series, book_series)

            others = {i: journal.load_series(_series_path(i), r["series_sha256"])
                      for i, r in results.items()}
            nearest = self._nearest(series, others, declarations)

            moments = stats.estimate(stats.monthly(series).values)
            alpha_moments = None if hedged is None else stats.estimate(hedged)
            trials = len(declarations)  # every declared run of the account, all projects
            counts = {"account": trials,
                      "project": sum(d["project"] == declared["project"] for d in declarations.values())}
            if any(s is None for s in others.values()):
                counts["clusters"] = stats.not_compared("a series is missing")
            else:
                counts["clusters"] = stats.clusters([*others.values(), series])

            current = {"type": "result", "run_id": self.id, "moments": moments,
                       "alpha_moments": alpha_moments, "series_sha256": journal.sha256(encoded)}
            points, peaks = _dispersion([*entries, current])

            def deflate(values, field):
                std = stats.cross_trial_std(values, trials, points[field], peaks[field])
                return stats.deflated(values, trials, std)

            account = deflate(moments, "moments")
            selection = settings["selection"]
            if selection:
                chosen = stats.no_more_lenient(stats.deflated(
                    moments, trials + selection["trials"],
                    stats.floored(moments, selection["sharpe_std"] / 12 ** 0.5)), account)
            else:
                chosen = stats.not_computed("no selection declared in registry.yml")
            alpha = stats.not_computed("no alpha")
            if hedged is not None:
                alpha = stats.no_more_lenient(deflate(alpha_moments, "alpha_moments"), account)
            dsr = {"account": account, "selection": chosen, "alpha": alpha,
                   "threshold": stats.THRESHOLD}

            entry = {
                "type": "result", "run_id": self.id, "logged_at": _now(), "clock": "local",
                "data": data, "duplicate_of": duplicate, "series_sha256": journal.sha256(encoded),
                "metrics": stats.summary(series), "moments": moments,
                "alpha_moments": alpha_moments, "book": book, "nearest": nearest,
                "dsr": dsr, "trials": counts,
                "stress": scenarios, "series": stats.monthly_series(series, market),
            }
            if verdict is not None:
                entry["verdict"] = verdict
            journal.write_atomic(_series_path(self.id), encoded)
            journal.append(entry)
        other = declarations.get(nearest.get("run_id"))
        named = bool(other and other["settings"]["send"].get("names", True))
        payload.write(payload.result(declared, entry, named))
        self.result = entry
        from . import qa  # here: it imports this module
        qa.publish()  # the DSR they show counts this trial
        if declared["settings"].get("sync"):
            sync.auto(self.id, declarations)
        return entry

    def set_verdict(self, verdict) -> dict:
        """Add the verdict of a logged run that has none. Once: it cannot be changed."""
        cfg.verdict(verdict)
        with journal.lock():
            entries = journal.read()
            declarations, results = _split(entries)
            if self.id not in results:
                raise RegistryError(f"run {self.id} has no results: give the verdict to log")
            entry = next((e for e in entries
                          if e.get("type") == "verdict" and e["run_id"] == self.id), None)
            declared_one = results[self.id].get("verdict") or (entry or {}).get("verdict")
            # The same value again only rewrites the outbox file (an interrupted call).
            if declared_one and (entry is None or declared_one != verdict):
                raise RegistryError(f"run {self.id} already has the verdict {declared_one}: "
                                    f"it cannot be changed")
            if entry is None:
                entry = {"type": "verdict", "run_id": self.id, "verdict": verdict,
                         "recorded_at": _now(), "clock": "local"}
                journal.append(entry)
        payload.write(payload.verdict(entry))
        if declarations[self.id]["settings"].get("sync"):
            sync.auto(self.id, declarations)
        return entry

    def check(self, gate, passed) -> dict:
        """State whether a logged run clears a condition to go to production: ``costs``
        (its returns include trading costs), ``tradewind`` (replayed in Tradewind, no
        unexplained gap) or ``paper`` (paper traded as expected). Stating it again replaces it."""
        cfg.gate(gate, passed)
        with journal.lock():
            declarations, results = _split(journal.read())
            if self.id not in results:
                raise RegistryError(f"run {self.id} has no results: log them first")
            entry = {"type": "check", "run_id": self.id, "gate": gate, "passed": passed,
                     "recorded_at": _now(), "clock": "local"}
            journal.append(entry)
        payload.write(payload.check(entry))
        if declarations[self.id]["settings"].get("sync"):
            sync.auto(self.id, declarations)
        return entry

    def _nearest(self, series, others, declarations) -> dict:
        if not others:
            return stats.not_compared("no other logged run")
        missing = sum(s is None for s in others.values())
        if missing:
            return stats.not_compared(f"{missing} run series missing on this machine")
        found = []
        for run_id, other in others.items():
            value, months = stats.correlation(series, other)
            if value is not None:
                found.append((abs(value), value, months, run_id))
        if not found:
            return stats.not_compared(f"no run with {stats.MIN_MONTHS} common months")
        _, value, months, run_id = max(found)
        return {"status": "compared", "correlation": value, "months": months, "run_id": run_id,
                "name": declarations[run_id]["name"], "compared_runs": len(found),
                "other_runs": len(others)}


def history(project=None) -> dict:
    """Runs of the account, with deflated Sharpe ratios recomputed at today's trial count."""
    entries = journal.snapshot()
    declarations, results = _split(entries)
    trials = len(declarations)
    points, peaks = _dispersion(entries)
    added = {e["run_id"]: e["verdict"] for e in entries if e.get("type") == "verdict"}
    checks = {}
    for e in entries:
        if e.get("type") == "check":
            checks.setdefault(e["run_id"], {})[e["gate"]] = e["passed"]
    runs = []
    for run_id, d in declarations.items():
        if project is not None and d["project"] != project:
            continue
        r = results.get(run_id)
        row = {"run_id": run_id, "name": d["name"], "project": d["project"],
               "declared_at": d["declared_at"], "clock": d["clock"], "why": d["why"],
               "fails_if": d["fails_if"], "duplicate_of": d["duplicate_of"], "result": r,
               "verdict": (r or {}).get("verdict") or added.get(run_id),
               "checks": checks.get(run_id, {})}
        if r:
            row["duplicate_of"] = r["duplicate_of"]
            selection = d["settings"]["selection"]
            std = stats.cross_trial_std(r["moments"], trials, points["moments"], peaks["moments"])
            row["dsr_account_now"] = stats.deflated(r["moments"], trials, std)
            row["dsr_selection_now"] = stats.no_more_lenient(stats.deflated(
                r["moments"], trials + selection["trials"],
                stats.floored(r["moments"], selection["sharpe_std"] / 12 ** 0.5)),
                row["dsr_account_now"]) if selection else r["dsr"]["selection"]
        runs.append(row)
    asked = {e["question_id"]: e for e in entries if e.get("type") == "question"}
    shown = [{k: v for k, v in q.items() if k != "settings"} for q in asked.values()
             if project is None or q["project"] == project]
    return {"trials": trials, "logged": len(results), "runs": runs, "questions": shown}
