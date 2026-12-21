"""``python -m pwb.registry``: init, declare, log, check, verdict, history, book, push, push-returns."""

import argparse
import json
import sys
import uuid
import warnings
from pathlib import Path

import pandas as pd

from . import api, experiments, qa, sync
from . import config as cfg
from .errors import RegistryError

TEMPLATE = """project: {project}
# What the payload may contain. Code, data and positions are never included; monthly returns
# only with series: yes (they draw the charts of "My experiments", seen by you alone).
# why and fails_if are never sent. names: run names; config: scalar parameters; questions: the
# words of your questions, sub-questions and conclusions.
send: {{config: no, names: yes, metrics: yes, repo_name: no, subfolder: no, series: no, questions: no}}
# book: my-book           # a local series: python -m pwb.registry book my-book returns.csv
on_duplicate: warn        # warn | block
sync: no                  # yes: send to "My experiments" at declare and log (PWB_API_KEY)
# selection: {{trials: 1000, sharpe_std: 0.5}}   # catalogue the strategy was picked from
"""


def read_csv(path) -> pd.Series:
    """Two columns with a header: date, return."""
    try:
        frame = pd.read_csv(path)
        if frame.shape[1] != 2:
            raise ValueError("expected two columns: date, return")
        return pd.Series(frame.iloc[:, 1].to_numpy(dtype=float),
                         index=pd.to_datetime(frame.iloc[:, 0]))
    except (OSError, ValueError) as error:
        raise RegistryError(f"cannot read {path}: {error}") from None


def pairs(values):
    if values is None:
        return None
    if not all("=" in v for v in values):
        raise RegistryError("--data takes name=revision")
    return dict(v.split("=", 1) for v in values if v)


def cell(block, key="value") -> str:
    value = (block or {}).get(key)
    return "-" if value is None else f"{value:.2f}"


ORDER = ("in_progress", "not_started", "frozen", "done", "ko")


def show_questions(found, runs) -> set:
    """The questions, the open ones first; returns the runs they cover."""
    by_id = {r["run_id"]: r for r in runs}
    covered = set()
    for q in sorted(found, key=lambda q: ORDER.index(q["status"])):
        print(f"[{q['status']}] {q['question_id']} {q['title']}")
        if q["conclusion"]:
            print(f"    conclusion: {q['conclusion']}")
        for number, item in enumerate(q["items"], 1):
            run = by_id.get(item.get("run_id"))
            covered.add(item.get("run_id"))
            parts = [f"    {number}. {item['text']}"]
            if item.get("answer"):
                parts.append(item["answer"])
            if run and run["result"]:
                parts.append(f"sharpe {cell(run['result'].get('metrics'), 'sharpe')}, "
                             f"dsr {cell(run.get('dsr_account_now'))} (run {run['run_id']})")
            elif run:
                parts.append(f"run {run['run_id']} has no result")
            elif not item.get("answer"):
                parts.append("not tested yet")
            print(" | ".join(parts))
    return covered


def show(history) -> None:
    print(f"{history['trials']} trials on this account (all projects), {history['logged']} logged")
    covered = show_questions(history.get("questions", []), history["runs"])
    if covered:
        print("\nruns without a question:")
    header = ("run", "project", "name", "declared (local)", "verdict", "sharpe", "alpha_t", "corr_book",
              "nearest", "dsr_account", "dsr_sel", "duplicate_of")
    rows = [header]
    for run in history["runs"]:
        if run["run_id"] in covered:
            continue
        r = run["result"] or {}
        rows.append((
            run["run_id"], run["project"], run["name"], run["declared_at"], run["verdict"] or "-",
            cell(r.get("metrics"), "sharpe") if r else "no result",
            cell(r.get("book"), "alpha_t"), cell(r.get("book"), "correlation"),
            cell(r.get("nearest"), "correlation"), cell(run.get("dsr_account_now")),
            cell(run.get("dsr_selection_now")), run["duplicate_of"] or "-",
        ))
    widths = [max(len(str(row[i])) for row in rows) for i in range(len(header))]
    for row in rows:
        print("  ".join(str(v).ljust(w) for v, w in zip(row, widths)).rstrip())


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m pwb.registry", description="Local registry of experiments.")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("init", help="create .pwb/registry.yml in the current folder")
    p.add_argument("--project", help="sent with every run; default: a neutral random name")
    p = sub.add_parser("declare", help="declare a run before computing it; prints its id")
    p.add_argument("--config", required=True, help="JSON object of the run parameters")
    p.add_argument("--why", required=True)
    p.add_argument("--fails-if", required=True)
    p.add_argument("--name")
    p.add_argument("--question", metavar="QUESTION_ID", help="the question this run answers")
    p.add_argument("--no-question", action="store_true", help="only if the user wants a run that answers none")
    p.add_argument("--data", action="append", metavar="NAME=REVISION")
    p = sub.add_parser("log", help="log the excess returns of a declared run")
    p.add_argument("run_id")
    p.add_argument("returns", help="CSV: date,return")
    p.add_argument("--rf", help="CSV of cash returns, if returns are total returns")
    p.add_argument("--data", action="append", metavar="NAME=REVISION")
    p.add_argument("--verdict", choices=cfg.VERDICTS, help="what you conclude against fails_if")
    p.add_argument("--benchmark", help="CSV of market returns")
    p.add_argument("--stress", action="append", metavar="NAME=CSV", help="a stressed rerun")
    p = sub.add_parser("check", help="state a condition to go to production")
    p.add_argument("run_id")
    p.add_argument("gate", choices=cfg.GATES)
    p.add_argument("passed", choices=("yes", "no"))
    p = sub.add_parser("verdict", help="add the verdict of a logged run that has none, once")
    p.add_argument("run_id")
    p.add_argument("verdict", choices=cfg.VERDICTS)
    p = sub.add_parser("history", help="list runs and trial counts")
    p.add_argument("--project")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("question", help="open a question, add or answer a sub-question, set its status")
    q = p.add_subparsers(dest="action", required=True)
    a = q.add_parser("open", help="prints the id of the new question")
    a.add_argument("title")
    a = q.add_parser("ask", help="add a sub-question")
    a.add_argument("question_id")
    a.add_argument("text")
    a.add_argument("--answer")
    a.add_argument("--run")
    a = q.add_parser("answer", help="answer sub-question NUMBER")
    a.add_argument("question_id")
    a.add_argument("number", type=int)
    a.add_argument("answer", nargs="?")
    a.add_argument("--run")
    a = q.add_parser("close", help="done, with its conclusion")
    a.add_argument("question_id")
    a.add_argument("conclusion")
    a = q.add_parser("status", help="set the status")
    a.add_argument("question_id")
    a.add_argument("status", choices=qa.STATUSES)
    a.add_argument("--conclusion")
    p = sub.add_parser("book", help="register a local book series")
    p.add_argument("name")
    p.add_argument("returns", help="CSV: date,return (excess)")
    p = sub.add_parser("push", help="send the outbox to the site (key read in PWB_API_KEY)")
    p.add_argument("--project")
    p = sub.add_parser("push-returns", help="send a series of monthly total returns as a version "
                                            "of an experiment (needs the site's EXPERIMENT_SHEETS switch)")
    p.add_argument("experiment", help="the title of the experiment")
    p.add_argument("returns", nargs="?", help="CSV: date,return (monthly, simple: 0.012 is 1.2 percent); "
                                              "omit with --from-run")
    p.add_argument("--unit", default=None, choices=experiments.UNITS,
                   help="total (default) or excess: already above cash, as the registry stores runs")
    p.add_argument("--from-run", dest="from_run", metavar="RUN_ID",
                   help="read the series, the commit and the label of a run from the local journal "
                        "(its series are above cash: --unit excess is implied)")
    p.add_argument("--commit", help="git hash of the code (default: HEAD of the current folder)")
    p.add_argument("--benchmark", default="SPY", choices=experiments.BENCHMARKS)
    p.add_argument("--label")
    p.add_argument("--untried", type=int, default=0, help="variants tried and not pushed")
    p.add_argument("--experiment-file", dest="experiment_file")
    return ap


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    with warnings.catch_warnings():  # restores showwarning for in-process callers
        warnings.showwarning = lambda message, *a, **k: print(f"warning: {message}", file=sys.stderr)
        return run(args)


def push(project=None) -> int:
    runs = None
    if project is not None:
        runs = [r["run_id"] for r in api.history(project)["runs"]]
    report = sync.push(runs)
    for name, reason in report["failed"].items():
        print(f"error: {name}: {reason}", file=sys.stderr)
    print(f"{len(report['sent'])} sent, {report['pending']} waiting")
    return 1 if report["failed"] else 0


def run(args) -> int:
    try:
        if args.command == "init":
            target = Path.cwd() / cfg.RELATIVE
            # Not the folder name: the project is sent even when folders are masked.
            project = cfg.name(args.project or f"project-{uuid.uuid4().hex[:6]}", "project")
            if target.exists():
                raise RegistryError(f"{cfg.RELATIVE} already exists")
            target.parent.mkdir(exist_ok=True)
            target.write_text(TEMPLATE.format(project=json.dumps(project)), encoding="utf-8")
            print(f"created {cfg.RELATIVE}; commit it before declaring a run")
        elif args.command == "declare":
            try:
                config = json.loads(args.config)
            except ValueError:
                raise RegistryError("--config must be a JSON object") from None
            run = api.init(config, args.why, args.fails_if, question=args.question,
                           no_question=args.no_question, name=args.name, data=pairs(args.data))
            print(run.id)
        elif args.command == "log":
            rf = read_csv(args.rf) if args.rf else None
            out = api.resume(args.run_id).log(read_csv(args.returns), rf=rf, data=pairs(args.data),
                                               verdict=args.verdict,
                                               benchmark=read_csv(args.benchmark) if args.benchmark else None,
                                               stress=None if args.stress is None else {
                                                   name: read_csv(path) for name, path in pairs(args.stress).items()})
            print(json.dumps({k: out[k] for k in ("metrics", "book", "nearest", "dsr", "trials",
                                                  "duplicate_of")}, indent=2))
        elif args.command == "verdict":
            api.resume(args.run_id).set_verdict(args.verdict)
            print(f"verdict {args.verdict} recorded for run {args.run_id}; "
                  f"`python -m pwb.registry push` sends what was not sent")
        elif args.command == "check":
            api.resume(args.run_id).check(args.gate, args.passed == "yes")
            print(f"{args.gate}: {args.passed} recorded for run {args.run_id}")
        elif args.command == "question":
            if args.action == "open":
                print(qa.question(args.title).id)
                return 0
            found = qa.open_question(args.question_id)
            if args.action == "ask":
                print(found.ask(args.text, answer=args.answer, run=args.run))
            elif args.action == "answer":
                found.answer(args.number, args.answer, run=args.run)
            elif args.action == "close":
                found.close(args.conclusion)
            else:
                found.set_status(args.status, args.conclusion)
        elif args.command == "history":
            qa.pull_quietly()
            history = api.history(args.project)
            print(json.dumps(history, indent=2)) if args.json else show(history)
        elif args.command == "push":
            return push(args.project)
        elif args.command == "push-returns":
            if args.from_run:
                if args.returns:
                    raise RegistryError("give a CSV or --from-run, not both")
                if args.unit == "total":
                    raise RegistryError("the series of a run are above cash: use --unit excess or leave --unit out")
                run = experiments.from_run(args.from_run)
                series, unit = run["returns"], "excess"
                commit = args.commit or run["commit"]
                label = args.label or run["label"]
            elif args.returns:
                series, unit, commit, label = read_csv(args.returns), args.unit or "total", args.commit, args.label
            else:
                raise RegistryError("give a CSV of returns, or --from-run RUN_ID")
            print(experiments.summary(experiments.push_returns(
                args.experiment, series, commit=commit, benchmark=args.benchmark, label=label,
                untried=args.untried, experiment_file=args.experiment_file, unit=unit)))
        else:
            api.save_book(args.name, read_csv(args.returns))
            print(f"book {args.name} saved")
    except RegistryError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0
