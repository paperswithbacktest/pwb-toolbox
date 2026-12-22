import json
import multiprocessing
import os
import subprocess
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from pwb import registry
from pwb.registry import cli, journal
from pwb.research_statistics import deflated_sharpe_ratio, estimate_sharpe, expected_maximum_sharpe

SECRET_CODE = "SENTINEL_SECRET_SIGNAL = 42\n"
SECRET_DATA = "ticker,price\nSENTINEL_TICKER,123.456789\n"


def returns(seed=0, months=60, daily=False):
    rng = np.random.default_rng(seed)
    if daily:
        index = pd.bdate_range("2015-01-01", periods=months * 21)
        return pd.Series(rng.normal(0.0004, 0.01, len(index)), index=index)
    index = pd.date_range("2015-01-31", periods=months, freq=pd.offsets.MonthEnd())
    return pd.Series(rng.normal(0.008, 0.03, months), index=index)


def git(cwd, *args):
    subprocess.run(["git", "-C", str(cwd), "-c", "user.name=t", "-c", "user.email=t@t",
                    "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", *args],
                   check=True, capture_output=True)


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name).resolve()
        patcher = mock.patch.dict(os.environ, {"PWB_HOME": str(self.tmp / "home")})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.repo = self.make_repo("secretrepo")
        self.project = self.make_project(self.repo, "strategies/alloc")

    def make_repo(self, name):
        repo = self.tmp / name
        repo.mkdir()
        git(repo, "init", "-q")
        return repo

    def make_project(self, repo, sub, extra="", code=SECRET_CODE):
        folder = repo / sub
        (folder / ".pwb").mkdir(parents=True)
        (folder / ".pwb/registry.yml").write_text("project: allocation\n" + extra)
        (folder / "strategy.py").write_text(code)
        (folder / "prices.csv").write_text(SECRET_DATA)
        self.commit(repo)
        return folder

    def commit(self, repo):
        git(repo, "add", "--all")
        git(repo, "commit", "-q", "-m", "c", "--allow-empty")

    def configure(self, extra):
        (self.project / ".pwb/registry.yml").write_text("project: allocation\n" + extra)
        self.commit(self.repo)

    def declare(self, config=None, data=None, project=None, **kwargs):
        if "question" not in kwargs:
            kwargs.setdefault("no_question", True)
        return registry.init({"lookback": 252} if config is None else config, "why", "fails",
                        data={"ETF": "r1"} if data is None else data,
                        path=project or self.project, **kwargs)

    def config_file(self):
        return self.project / ".pwb/registry.yml"

    def outbox(self, run_id, kind):
        return json.loads((self.tmp / "home/outbox" / f"{run_id}.{kind}.json").read_text())


class Discovery(Base):
    def test_nearest_config_wins(self):
        deeper = self.project / "a/b"
        deeper.mkdir(parents=True)
        self.assertEqual(self.declare(project=deeper).declaration["subfolder"], "strategies/alloc")
        self.make_project(self.repo, "strategies/alloc/a")
        self.assertEqual(self.declare({"x": 1}, project=deeper).declaration["subfolder"],
                         "strategies/alloc/a")

    def test_search_stops_at_the_repository(self):
        (self.tmp / ".pwb").mkdir()
        (self.tmp / ".pwb/registry.yml").write_text("project: outside\n")
        with self.assertRaises(registry.ConfigError):
            self.declare(project=self.make_repo("bare"))

    def test_bad_settings_are_refused(self):
        for extra in ("send: {repo: no}\n", "send: {config: 'no'}\n", "on_duplicate: ask\n",
                      "selection: {trials: 0, sharpe_std: 1}\n", "bok: x\n", "book: ../x\n"):
            self.configure(extra)
            with self.assertRaises(registry.ConfigError, msg=extra):
                self.declare()


class QuestionRequired(Base):
    """A run answers a question, or the user said it answers none."""

    def setUp(self):
        super().setUp()
        self.configure("")

    def test_a_run_without_a_question_is_refused_and_says_what_to_do(self):
        asked = registry.question("Does cash help?", path=self.project)
        with self.assertRaises(registry.ConfigError) as caught:
            registry.init({"a": 1}, "why", "fails", path=self.project)
        message = str(caught.exception)
        self.assertIn(asked.id, message)
        self.assertIn("question=ID", message)
        self.assertEqual(registry.history()["runs"], [])

    def test_the_declaration_names_its_question(self):
        asked = registry.question("Does cash help?", path=self.project)
        by_object = registry.init({"a": 1}, "why", "fails", question=asked, path=self.project)
        by_id = registry.init({"a": 2}, "why", "fails", question=asked.id, path=self.project)
        for run in (by_object, by_id):
            sent = json.loads((self.tmp / "home/outbox" / f"{run.id}.declaration.json").read_text())
            self.assertEqual(sent["question_id"], asked.id)
            self.assertNotIn("no_question", sent)

    def test_an_unknown_question_or_both_words_are_refused(self):
        with self.assertRaises(registry.RegistryError):
            registry.init({"a": 1}, "why", "fails", question="0123456789ab", path=self.project)
        asked = registry.question("Does cash help?", path=self.project)
        with self.assertRaises(registry.ConfigError):
            registry.init({"a": 1}, "why", "fails", question=asked, no_question=True, path=self.project)

    def test_no_question_is_said_in_so_many_words(self):
        run = registry.init({"a": 1}, "why", "fails", no_question=True, path=self.project)
        sent = json.loads((self.tmp / "home/outbox" / f"{run.id}.declaration.json").read_text())
        self.assertIs(sent["no_question"], True)
        self.assertNotIn("question_id", sent)


class Inert(Base):
    """Without ``.pwb/registry.yml`` nothing is written; reading writes nothing either."""

    def test_no_config_no_effect(self):
        bare = self.make_repo("bare")
        for refused in (lambda: registry.init({}, "why", "fails", no_question=True, path=bare),
                        lambda: registry.save_book("meta", returns(), path=bare)):
            with self.assertRaises(registry.ConfigError):
                refused()
        self.assertEqual(registry.history()["runs"], [])
        with self.assertRaises(registry.RegistryError):
            registry.resume("unknown")
        self.assertFalse((self.tmp / "home").exists())

    def test_import_is_light_and_has_no_effect(self):
        code = ("import sys; from pwb import registry; "
                "print([m for m in ('scipy', 'datasets', 'pwb.backtesting') if m in sys.modules])")
        root = Path(__file__).resolve().parents[1]
        env = dict(os.environ, PYTHONPATH=str(root))
        out = subprocess.run([sys.executable, "-c", code], env=env, cwd=self.tmp, check=True,
                             capture_output=True, text=True).stdout
        self.assertEqual(out.strip(), "[]")
        self.assertFalse((self.tmp / "home").exists())


class Series(Base):
    """Monthly returns, stress scenarios and conditions to go to production."""

    def logged(self, extra="", **kwargs):
        self.configure(extra)
        run = self.declare()
        run.log(returns(1, daily=True, months=48), **kwargs)
        return run

    def test_series_leave_only_on_request(self):
        run = self.logged(benchmark=returns(2, daily=True, months=48))
        self.assertNotIn("series", self.outbox(run.id, "result"))

    def test_monthly_series_and_stress(self):
        market = returns(2, daily=True, months=48)
        run = self.logged("send: {series: yes}\n", benchmark=market,
                          stress={"costs x2": returns(1, daily=True, months=48) - 0.001})
        sent = self.outbox(run.id, "result")
        series = sent["series"]
        self.assertEqual(len(series["returns"]), sent["metrics"]["months"])
        self.assertEqual(len(series["benchmark"]), len(series["returns"]))
        self.assertEqual(series["start"], sent["metrics"]["start"][:7])
        self.assertEqual([row["name"] for row in sent["stress"]], ["costs x2"])
        self.assertLess(sent["stress"][0]["annual_return"], sent["metrics"]["annual_return"])

    def test_rf_is_taken_from_benchmark_and_stress(self):
        total = returns(1, daily=True, months=48)
        rf = pd.Series(0.0001, index=total.index)
        run = self.logged("send: {series: yes}\n", rf=rf, benchmark=total, stress={"same": total})
        sent = self.outbox(run.id, "result")
        self.assertEqual(sent["series"]["benchmark"], sent["series"]["returns"])
        self.assertAlmostEqual(sent["stress"][0]["sharpe"], sent["metrics"]["sharpe"])

    def test_conditions_are_stated_after_results_and_can_change(self):
        run = self.declare()
        with self.assertRaises(registry.RegistryError):
            run.check("costs", True)
        run.log(returns(1))
        with self.assertRaises(registry.ConfigError):
            run.check("vibes", True)
        run.check("costs", False)
        run.check("costs", True)
        self.assertIs(self.outbox(run.id, "check-costs")["passed"], True)
        self.assertEqual(registry.history()["runs"][0]["checks"], {"costs": True})


class Git(Base):
    def test_modified_or_untracked_tree_is_refused(self):
        (self.project / "strategy.py").write_text("x = 1\n")
        with self.assertRaises(registry.DirtyTree):
            self.declare()
        self.commit(self.repo)
        (self.repo / "new.py").write_text("x = 1\n")
        with self.assertRaises(registry.DirtyTree):
            self.declare()
        self.assertFalse((self.tmp / "home/journal.jsonl").exists())

    def test_fingerprint_is_the_subfolder_code_only(self):
        first = self.declare().declaration
        (self.repo / "elsewhere.py").write_text("x = 1\n")
        self.configure("send: {config: no}\n")
        second = self.declare({"x": 1}).declaration
        self.assertNotEqual(first["commit"], second["commit"])
        self.assertEqual(first["code_fingerprint"], second["code_fingerprint"])
        (self.project / "strategy.py").write_text("x = 2\n")
        self.commit(self.repo)
        self.assertNotEqual(self.declare({"x": 2}).declaration["code_fingerprint"],
                            first["code_fingerprint"])

    def test_log_requires_the_declared_code_but_accepts_outputs(self):
        run = self.declare()
        (self.project / "strategy.py").write_text("x = 1\n")
        with self.assertRaises(registry.DirtyTree):
            run.log(returns())
        self.commit(self.repo)
        with self.assertRaisesRegex(registry.RegistryError, "code changed"):
            run.log(returns())
        run = self.declare({"x": 1})
        (self.project / "result.csv").write_text("out\n")
        run.log(returns())


class Journal(Base):
    def test_results_need_a_declaration_and_are_logged_once(self):
        with self.assertRaises(registry.RegistryError):
            registry.resume("unknown")
        run = self.declare()
        entries = journal.read()
        self.assertEqual([e["type"] for e in entries], ["declaration"])
        self.assertEqual(entries[0]["clock"], "local")
        registry.resume(run.id).log(returns())
        with self.assertRaisesRegex(registry.RegistryError, "already has results"):
            run.log(returns())
        self.assertEqual([e["type"] for e in journal.read()], ["declaration", "result"])

    def test_edits_are_detected(self):
        self.declare()
        self.declare({"x": 1})
        path = self.tmp / "home/journal.jsonl"
        path.write_text(path.read_text().replace('"why":"why"', '"why":"new"', 1))
        with self.assertRaises(registry.JournalError):
            self.declare({"x": 2})

    def test_concurrent_writers(self):
        context = multiprocessing.get_context("spawn")
        workers = [context.Process(target=_worker, args=(str(self.project), i)) for i in range(8)]
        for w in workers:
            w.start()
        for w in workers:
            w.join(120)
        self.assertEqual([w.exitcode for w in workers], [0] * 8)
        history = registry.history()
        self.assertEqual((history["trials"], history["logged"]), (8, 8))

    def test_invalid_inputs(self):
        for bad in ({"r": list(np.arange(40.0))}, {"d": {str(i): 0.1 for i in range(80)}},
                    {"s": returns()}, {"code": "a\nb"}):
            with self.assertRaises(registry.ConfigError):
                self.declare(bad)
        with self.assertRaises(registry.ConfigError):
            registry.init({}, "", "fails", no_question=True, path=self.project)
        run = self.declare()
        bad = returns()
        bad.iloc[3] = np.nan
        for series in (bad, [0.1, 0.2], returns().reset_index(drop=True)):
            with self.assertRaises(registry.RegistryError):
                run.log(series)


def _worker(project, i):
    run = registry.init({"i": i}, "why", "fails", no_question=True, data={}, path=project)
    run.log(returns(i))


class Duplicates(Base):
    def test_warn(self):
        first = self.declare()
        with self.assertWarns(registry.DuplicateRunWarning):
            second = self.declare()
        self.assertEqual(second.declaration["duplicate_of"], first.id)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.declare(data={"ETF": "r2"})
            self.declare({"lookback": 126})

    def test_block_across_copies_without_prompting(self):
        self.configure("on_duplicate: block\n")
        self.declare()
        copy = self.make_project(self.make_repo("other"), "x", "on_duplicate: block\n")
        with mock.patch("builtins.input", side_effect=AssertionError("prompted")):
            with self.assertRaises(registry.DuplicateRun):
                self.declare(project=copy)
        self.assertEqual(registry.history()["trials"], 1)
        with self.assertRaises(registry.ConfigError):
            registry.init({}, "why", "fails", no_question=True, path=self.project)

    def test_revisions_given_at_log(self):
        first = registry.init({}, "why", "fails", no_question=True, path=self.project)
        first.log(returns(), data={"ETF": "r1"})
        with self.assertWarns(registry.DuplicateRunWarning):
            second = registry.init({}, "why", "fails", no_question=True, path=self.project)
        with self.assertWarns(registry.DuplicateRunWarning):
            self.assertEqual(second.log(returns(), data={"ETF": "r1"})["duplicate_of"], first.id)
        with self.assertWarns(registry.DuplicateRunWarning):
            self.declare({})


class Comparisons(Base):
    def test_alpha_and_t_against_book(self):
        book = returns(1)
        series = 0.002 + 0.5 * book + returns(2) * 0.2
        registry.save_book("meta", book, path=self.project)
        self.configure("book: meta\n")
        out = self.declare().log(series)["book"]
        x = np.column_stack([np.ones(60), book])
        coef, rss = np.linalg.lstsq(x, series, rcond=None)[:2]
        se = np.sqrt(rss[0] / 58 * np.linalg.inv(x.T @ x)[0, 0])
        self.assertEqual(out["months"], 60)
        self.assertAlmostEqual(out["alpha_annual"], coef[0] * 12)
        self.assertAlmostEqual(out["beta"], coef[1])
        self.assertAlmostEqual(out["alpha_t"], coef[0] / se)
        self.assertAlmostEqual(out["correlation"], np.corrcoef(series, book)[0, 1])

    def test_not_compared(self):
        self.assertEqual(self.declare({"a": 0}).log(returns())["book"]["status"], "not compared")
        self.configure("book: meta\n")
        self.assertIn("not found", self.declare({"a": 1}).log(returns())["book"]["reason"])
        registry.save_book("meta", returns(1, months=35), path=self.project)
        out = self.declare({"a": 2}).log(returns())["book"]
        self.assertEqual(out["status"], "not compared")
        self.assertNotIn("alpha_annual", out)

    def test_daily_series_share_the_same_window(self):
        series = returns(3, daily=True)
        registry.save_book("meta", series.iloc[10:-10], path=self.project)
        self.configure("book: meta\n")
        out = self.declare().log(series)["book"]
        self.assertAlmostEqual(out["correlation"], 1.0)
        self.assertAlmostEqual(out["alpha_annual"], 0.0)

    def test_nearest_run_and_missing_series(self):
        base = returns(1)
        first = self.declare({"a": 1}, name="base")
        first.log(base)
        self.declare({"a": 2}).log(returns(2))
        out = self.declare({"a": 3}).log(base + returns(3) * 0.05)
        self.assertEqual(out["nearest"]["name"], "base")  # kept locally, whatever is sent
        self.assertGreater(out["nearest"]["correlation"], 0.9)
        self.assertEqual(out["trials"]["clusters"], 2)
        (self.tmp / "home/series" / f"{first.id}.csv").unlink()
        out = self.declare({"a": 4}).log(base)
        self.assertEqual(out["nearest"]["status"], "not compared")
        self.assertNotIn("correlation", out["nearest"])
        self.assertEqual(out["trials"]["clusters"]["status"], "not compared")

    def test_rf_is_subtracted(self):
        series = returns()
        out = self.declare().log(series, rf=pd.Series(0.008, index=series.index))
        self.assertAlmostEqual(out["metrics"]["annual_return"],
                               np.prod(1 + series - 0.008) ** 0.2 - 1)


class Trials(Base):
    def test_counters_span_projects(self):
        self.declare()
        other = self.make_project(self.make_repo("two"), "p", code="y = 1\n")
        (other / ".pwb/registry.yml").write_text("project: momentum\n")
        self.commit(other.parent)
        out = self.declare(project=other).log(returns())
        self.assertEqual((out["trials"]["account"], out["trials"]["project"]), (2, 1))
        self.assertEqual(len(registry.history("momentum")["runs"]), 1)
        self.assertEqual(registry.history("momentum")["trials"], 2)

    def test_two_deflated_sharpe_ratios(self):
        self.configure("selection: {trials: 100, sharpe_std: 0.5}\n")
        a, b = returns(1), returns(2)
        self.declare({"a": 1}).log(a)
        out = self.declare({"a": 2}).log(b)["dsr"]
        std = max(np.std([estimate_sharpe(a).sharpe, estimate_sharpe(b).sharpe], ddof=1), 60 ** -0.5)
        self.assertAlmostEqual(out["account"]["value"], deflated_sharpe_ratio(estimate_sharpe(b), std, 2))
        self.assertAlmostEqual(out["selection"]["value"], deflated_sharpe_ratio(
            estimate_sharpe(b), max(0.5 / 12 ** 0.5, 60 ** -0.5), 102))
        self.declare({"a": 3})
        self.assertEqual(registry.history()["runs"][1]["dsr_account_now"]["trials"], 3)

    def test_without_toolbox_it_says_so(self):
        with mock.patch.dict(sys.modules, {"pwb.research_statistics": None}):
            out = self.declare().log(returns())
        self.assertEqual(out["dsr"]["account"]["status"], "not computed")
        self.assertIn("not installed", out["dsr"]["account"]["reason"])


class Payload(Base):
    def run_one(self, extra):
        git(self.repo, "remote", "add", "origin", "https://user:TOKEN@github.com/me/secretrepo.git")
        registry.save_book("privatebook", returns(1), path=self.project)
        self.configure("book: privatebook\nselection: {trials: 10, sharpe_std: 0.5}\n" + extra)
        self.declare({"a": 0}).log(returns(5))
        run = registry.init(
            {"lookback": 252, "file": str(self.project / "prices.csv"), "note": "see ~/secret/x"},
            f"compare with {self.project}/strategy.py", r"fails like C:\Users\me\x or /tmp/y",
            no_question=True, data={"ETF": "r1"}, path=self.project)
        series = returns(6)
        run.log(series)
        text = "".join(p.read_text() for p in (self.tmp / "home/outbox").glob(f"{run.id}.*"))
        return run, series, text

    def numbers(self, value):
        if isinstance(value, dict):
            value = list(value.values())
        if isinstance(value, list):
            return [n for v in value for n in self.numbers(v)]
        return [value] if isinstance(value, float) else []

    def test_nothing_private_leaves_by_default(self):
        run, series, text = self.run_one("")
        for forbidden in ("SENTINEL", "123.456789", str(self.tmp), str(Path.home()), "secret/x",
                          "prices.csv", "compare with", "fails like", "lookback", "TOKEN",
                          "privatebook"):
            self.assertNotIn(forbidden, text)
        sent = self.numbers([self.outbox(run.id, k) for k in ("declaration", "result")])
        for value in series:
            self.assertFalse(any(abs(value - n) < 1e-12 for n in sent))
            self.assertNotIn(repr(float(value)), text)
        self.assertLess(len(sent), 40)
        declared = self.outbox(run.id, "declaration")
        self.assertEqual((declared["repo"], declared["subfolder"]), ("masked", "masked"))
        for key in ("config", "why", "fails_if"):
            self.assertEqual(declared[key], "masked")
        self.assertEqual(declared["name"], run.declaration["name"])
        self.assertIn("alpha_t", self.outbox(run.id, "result")["book"])

    def test_config_is_sent_on_request_and_free_text_never(self):
        run, _, _ = self.run_one("send: {notes: yes, config: yes}\n")
        declared = self.outbox(run.id, "declaration")
        self.assertEqual((declared["why"], declared["fails_if"]), ("masked", "masked"))
        self.assertEqual(declared["config"]["lookback"], 252)

    def test_only_scalar_parameters_are_sent(self):
        self.configure("send: {config: yes}\n")
        series = returns()
        run = self.declare({"n": 5, "flag": True, "tag": "x" * 150, "weights": [0.25, 0.75],
                            "by_date": {str(d.date()): float(v) for d, v in series.items()},
                            "code": ["def f():", "  return 1"], "text": [str(v) for v in series]})
        sent = self.outbox(run.id, "declaration")["config"]
        self.assertEqual(sent, {"n": 5, "flag": True, "tag": "masked", "weights": "masked",
                                "by_date": "masked", "code": "masked", "text": "masked"})
        for config in ({str(d.date()): float(v) for d, v in series.items()},
                       {f"p{i}": i for i in range(40)}):
            self.assertEqual(self.outbox(self.declare(config).id, "declaration")["config"], "masked")

    def test_dataset_revisions_are_identifiers(self):
        for data in ({"ETF": "see /tmp/x y"}, {"2020-01-31": "0.01"},
                     {f"d{i}": "r" for i in range(30)}):
            with self.assertRaises(registry.ConfigError):
                self.declare(data=data)

    def test_nearest_name_needs_both_runs_to_send_names(self):
        base = returns(1)
        self.configure("send: {names: no}\n")
        self.declare({"a": 1}, name="hidden-name").log(base)
        self.configure("")
        run = self.declare({"a": 2})
        run.log(base + returns(2) * 0.05)
        self.assertNotIn("name", self.outbox(run.id, "result")["nearest"])
        third = self.declare({"a": 3}, name="open-name")
        third.log(base + returns(2) * 0.05 + returns(3) * 0.001)
        self.assertEqual(self.outbox(third.id, "result")["nearest"]["name"], run.id)

    def test_masking(self):
        run, _, text = self.run_one(
            "send: {config: no, metrics: no, repo_name: no, subfolder: no}\n")
        for forbidden in ("secretrepo", "strategies/alloc", "lookback", "sharpe", "alpha_t"):
            self.assertNotIn(forbidden, text)
        declared = self.outbox(run.id, "declaration")
        for key in ("config", "repo", "subfolder"):
            self.assertEqual(declared[key], "masked")
        self.assertEqual(self.outbox(run.id, "result")["metrics"], "masked")


class Deflation(Base):
    MU = (0.009, -0.004, 0.0, 0.002, 0.004, -0.002)

    def series(self, i, seed=None):
        return returns(i if seed is None else seed) - 0.008 + self.MU[i]

    def test_reruns_never_raise_a_deflated_sharpe(self):
        book = returns(20)
        registry.save_book("meta", book, path=self.project)
        self.configure("book: meta\nselection: {trials: 3, sharpe_std: 0.1}\n")
        for i in range(6):
            self.declare({"i": i}).log(self.series(i))

        def figures():
            row = registry.history()["runs"][0]
            return row["dsr_account_now"]["value"], row["dsr_selection_now"]["value"]

        def probe(j):
            out = self.declare({"new": j}).log(self.series(0, seed=30))["dsr"]
            return out["account"]["value"], out["alpha"]["value"]

        before, first_probe = figures(), probe(0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # Rerunning the most average run is what narrows a dispersion.
            sharpes = [self.series(i).mean() / self.series(i).std() for i in range(6)]
            mid = int(np.argmin(np.abs(np.array(sharpes) - np.mean(sharpes))))
            for k in range(20):
                self.declare({"i": mid}).log(self.series(mid))
                self.declare({"i": mid}, data={"ETF": f"r{k + 2}"}).log(self.series(mid) + 1e-6 * k)
        for new, old in zip(figures() + probe(0), before + first_probe):
            self.assertLessEqual(new, old)

    def test_selection_and_alpha_are_never_above_account(self):
        registry.save_book("meta", returns(20), path=self.project)
        self.configure("book: meta\nselection: {trials: 2, sharpe_std: 0.01}\n")
        for i in range(6):
            out = self.declare({"i": i}).log(self.series(i))["dsr"]
            for key in ("selection", "alpha"):
                if out[key]["status"] == "computed":
                    self.assertLessEqual(out[key]["value"], out["account"]["value"], key)
        for row in registry.history()["runs"]:
            if row["dsr_selection_now"]["status"] == "computed":
                self.assertLessEqual(row["dsr_selection_now"]["value"],
                                     row["dsr_account_now"]["value"])


class NearCopies(Base):
    MU = (0.009, -0.006, -0.003, 0.0, 0.002, 0.004, -0.002, 0.001, 0.003, 0.005)

    def test_quasi_clones_never_raise_a_deflated_sharpe(self):
        registry.save_book("meta", returns(50, months=120), path=self.project)
        self.configure("book: meta\nselection: {trials: 5, sharpe_std: 0.01}\n")
        series = [returns(i, months=120) - 0.008 + mu for i, mu in enumerate(self.MU)]
        for i, s in enumerate(series):
            out = self.declare({"i": i}).log(s)
        middle = sorted(range(10), key=lambda i: series[i].mean())[5]

        def figures():
            return [row[key]["value"] for row in registry.history()["runs"][:10]
                    for key in ("dsr_account_now", "dsr_selection_now")]

        before, alphas = figures(), []
        for k in range(40):
            out = self.declare({"i": middle, "seed": k}).log(series[middle] + 1e-12 * (k + 1))
            alphas.append(out["dsr"]["alpha"]["value"])
            after = figures()
            for new, old in zip(after, before):
                self.assertLessEqual(new, old + 1e-12)
            before = after
        for old, new in zip(alphas, alphas[1:]):
            self.assertLessEqual(new, old * (1 + 1e-6))  # each clone's mean is 1e-12 higher

    def test_dispersion_is_at_least_the_sampling_error(self):
        series = returns(1)
        self.declare({"a": 1}).log(series)
        out = self.declare({"a": 2}).log(series + 1e-12)["dsr"]["account"]
        self.assertAlmostEqual(out["value"], deflated_sharpe_ratio(
            estimate_sharpe(series + 1e-12), 60 ** -0.5, 2))


    def test_a_sweep_declared_first_is_not_held_against_its_first_results(self):
        series = [returns(i) for i in range(6)]
        runs = [self.declare({"i": i}) for i in range(6)]
        for run, s in zip(runs, series):
            run.log(s)
        sharpes = [estimate_sharpe(s).sharpe for s in series]
        held = max(np.std(sharpes[:k], ddof=1) * expected_maximum_sharpe(1.0, k) for k in range(2, 7))
        std = max(np.std(sharpes, ddof=1), 60 ** -0.5, held / expected_maximum_sharpe(1.0, 6))
        self.assertAlmostEqual(registry.history()["runs"][0]["dsr_account_now"]["value"],
                               deflated_sharpe_ratio(estimate_sharpe(series[0]), std, 6))


class Recovery(Base):
    def failing_head(self):
        real = journal.write_atomic

        def write(path, data):
            if path.name == "journal.head":
                raise OSError(28, "No space left")
            return real(path, data)

        return mock.patch.object(journal, "write_atomic", write)

    def test_a_head_behind_catches_up_and_truncation_is_still_seen(self):
        self.declare()
        with self.failing_head():
            for k in range(3):
                with self.assertRaises(OSError):
                    self.declare({"k": k})
        self.assertEqual(registry.history()["trials"], 4)  # reading catches the head up
        path = self.tmp / "home/journal.jsonl"
        path.write_text("".join(path.read_text().splitlines(True)[:-1]))
        with self.assertRaises(registry.JournalError):
            registry.history()

    def test_a_partial_last_line_is_set_aside(self):
        self.declare()
        path = self.tmp / "home/journal.jsonl"
        whole = path.read_bytes()
        path.write_bytes(whole + b'{"type":"decl')
        with self.assertWarns(registry.JournalWarning):
            self.assertEqual(registry.history()["trials"], 1)
        self.assertEqual(path.read_bytes(), whole)
        aside = list((self.tmp / "home").glob("journal.partial-*"))
        self.assertEqual([f.read_bytes() for f in aside], [b'{"type":"decl'])
        self.declare({"x": 1})
        # An entry the head covers, cut short, is a truncation: refused and left untouched.
        cut = path.read_bytes()[:-5]
        path.write_bytes(cut)
        with self.assertRaises(registry.JournalError):
            registry.history()
        self.assertEqual(path.read_bytes(), cut)


class Fingerprint(Base):
    def test_include_exclude_and_more_code_files(self):
        self.configure("on_duplicate: block\n"
                       "fingerprint: {include: [params.json], exclude: ['results/*', out.yml]}\n")

        def write(name, content):
            (self.project / name).parent.mkdir(exist_ok=True)
            (self.project / name).write_text(content)
            self.commit(self.repo)

        run = self.declare()
        (self.project / "out.yml").write_text("new, untracked and excluded\n")
        run.log(returns())
        self.commit(self.repo)
        for name in ("out.yml", "results/r.yaml"):
            write(name, "sharpe: 2\n")
            with self.assertRaises(registry.DuplicateRun, msg=name):
                self.declare()
        seen = {run.declaration["code_fingerprint"]}
        for name in ("params.json", "model.yaml", "strat.js", "model.m", "Makefile"):
            write(name, "v1")
            seen.add(self.declare().declaration["code_fingerprint"])
        self.assertEqual(len(seen), 6)
        self.configure("fingerprint: {only: [x]}\n")
        with self.assertRaises(registry.ConfigError):
            self.declare()


class Review(Base):
    def test_committed_outputs_do_not_change_the_fingerprint(self):
        self.configure("on_duplicate: block\n")
        notebook = {"cells": [{"cell_type": "code", "source": ["x = 1"], "outputs": []}]}
        (self.project / "n.ipynb").write_text(json.dumps(notebook))
        self.commit(self.repo)
        self.declare()
        notebook["cells"][0]["outputs"] = ["ran"]
        (self.project / "n.ipynb").write_text(json.dumps(notebook))
        for name in ("result.csv", "result.json", "plot.png"):
            (self.project / name).write_text("1")
        self.commit(self.repo)
        with self.assertRaises(registry.DuplicateRun):
            self.declare()
        (self.project / "params.yaml").write_text("a: 1\n")
        self.commit(self.repo)
        self.declare()

    def test_integers_and_floats_are_the_same_config(self):
        self.configure("on_duplicate: block\n")
        self.declare({"lb": 1})
        with self.assertRaises(registry.DuplicateRun):
            self.declare({"lb": 1.0})

    def test_block_applies_at_log(self):
        self.configure("on_duplicate: block\n")
        self.declare().log(returns())
        run = self.declare(data={"ETF": "other"})
        with self.assertRaises(registry.DuplicateRun):
            run.log(returns(), data={"ETF": "r1"})
        self.assertEqual(registry.history()["logged"], 1)

    def test_truncated_or_edited_tail_is_refused(self):
        self.declare().log(returns())
        self.declare({"x": 1}).log(returns(1))
        journal_file = self.tmp / "home/journal.jsonl"
        lines = journal_file.read_text().splitlines(True)
        for tampered in ("".join(lines[:2]), "".join(lines[:-1]), "",
                         "".join(lines[:-1]) + lines[-1].replace('"sharpe":', '"sharpe":9')):
            journal_file.write_text(tampered)
            with self.assertRaises(registry.JournalError):
                registry.history()
        journal_file.unlink()
        with self.assertRaises(registry.JournalError):
            registry.history()
        journal_file.write_text("".join(lines))
        self.assertEqual(registry.history()["trials"], 2)

    def test_only_daily_or_monthly_returns(self):
        run = self.declare()
        for freq in (pd.offsets.QuarterEnd(), pd.offsets.Week(), pd.offsets.YearEnd()):
            bad = pd.Series(returns().values, index=pd.date_range("2000-01-01", periods=60, freq=freq))
            with self.assertRaisesRegex(registry.RegistryError, "daily or monthly"):
                run.log(bad)
        with self.assertRaisesRegex(registry.RegistryError, "daily or monthly"):
            run.log(returns().drop(returns().index[10:14]))
        run.log(returns(daily=True))

    def test_config_found_through_another_letter_case(self):
        other = Path(str(self.project).replace("secretrepo", "SecretRepo"))
        if not other.exists():
            self.skipTest("case-sensitive file system")
        self.assertEqual(self.declare(project=other).declaration["subfolder"], "strategies/alloc")


class Cli(Base):
    def test_init_declare_log_history(self):
        folder = self.repo / "cli"
        folder.mkdir()
        csv = self.tmp / "r.csv"
        returns().rename("return").rename_axis("date").to_csv(csv)
        previous = os.getcwd()
        os.chdir(folder)
        self.addCleanup(os.chdir, previous)

        def call(*args, code=0):
            with mock.patch("sys.stdout") as out, mock.patch("sys.stderr"):
                self.assertEqual(cli.main(list(args)), code)
            return "".join(c.args[0] for c in out.write.call_args_list)

        with mock.patch("warnings.showwarning"):
            call("init")
            call("init", code=1)
            self.assertNotIn('"cli"', (folder / ".pwb/registry.yml").read_text())
            self.commit(self.repo)
            call("book", "meta", str(csv))
            call("declare", "--config", '{"a": 1}', "--why", "w", "--fails-if", "f", code=1)  # no question
            question_id = call("question", "open", "Does it work?").strip()
            run_id = call("declare", "--config", '{"a": 1}', "--why", "w", "--fails-if", "f",
                          "--question", question_id).strip()
            self.assertIn('"sharpe"', call("log", run_id, str(csv), "--data", "ETF=r1"))
            call("log", "nope", str(csv), code=1)
            call("log", run_id, str(self.tmp / "absent.csv"), code=1)
            self.assertIn(run_id, call("history"))
            self.assertIn(run_id, call("history", "--json"))


class Verdicts(Base):
    def test_declared_at_log(self):
        run = self.declare()
        with self.assertRaises(registry.ConfigError):
            run.log(returns(), verdict="great")
        run.log(returns(), verdict="rejected")
        self.assertEqual(self.outbox(run.id, "result")["verdict"], "rejected")
        self.assertEqual(registry.history()["runs"][0]["verdict"], "rejected")
        for other in ("rejected", "passed"):
            with self.assertRaises(registry.RegistryError):
                registry.resume(run.id).set_verdict(other)

    def test_none_is_deduced(self):
        run = self.declare()
        run.log(returns())
        self.assertNotIn("verdict", self.outbox(run.id, "result"))
        self.assertIsNone(registry.history()["runs"][0]["verdict"])

    def test_added_once_without_touching_the_results(self):
        run = self.declare()
        with self.assertRaises(registry.RegistryError):
            registry.resume(run.id).set_verdict("rejected")  # no results yet
        run.log(returns())
        path = self.tmp / f"home/outbox/{run.id}.result.json"
        before, result = path.read_bytes(), journal.snapshot()[-1]
        self.assertEqual(cli.main(["verdict", run.id, "rejected"]), 0)
        self.assertEqual((path.read_bytes(), journal.snapshot()[1]), (before, result))
        sent = self.outbox(run.id, "verdict")
        self.assertEqual(sorted(sent), ["clock", "recorded_at", "run_id", "type", "verdict"])
        registry.resume(run.id).set_verdict("rejected")  # same again: nothing new
        self.assertEqual(len(journal.snapshot()), 3)
        self.assertEqual(cli.main(["verdict", run.id, "passed"]), 1)
        self.assertEqual(registry.history()["runs"][0]["verdict"], "rejected")
        # A journal holding a verdict still takes new runs.
        second = self.declare({"a": 1})
        second.log(returns(1))
        self.assertEqual(registry.history()["logged"], 2)

class UnknownEvents(Base):
    def test_an_event_of_a_later_version_is_ignored(self):
        first = self.declare()
        first.log(returns())
        with journal.lock():
            journal.read()
            journal.append({"type": "something-new", "run_id": first.id})
        second = self.declare({"a": 1})
        second.log(returns(1))
        history = registry.history()
        self.assertEqual((history["trials"], history["logged"]), (2, 2))


if __name__ == "__main__":
    unittest.main()
