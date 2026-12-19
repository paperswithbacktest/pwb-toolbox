"""The revision of every Hub dataset a run read, and pinning it (``PWB_DATASET_REVISIONS``).

A fake Hub holds a few commits of a few datasets (parquet files on disk) and
serves them through mocks of ``HfApi`` and ``hf_hub_download``: the loader, the
shard windows and the journal are the real ones. Nothing touches the network.
"""

import contextlib
import io
import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
from huggingface_hub.errors import HfHubHTTPError

import pwb.backtesting.commission as commission
import pwb.datasets as ds
from pwb.backtesting import BaseStrategy
from pwb.backtesting import backtest_engine as be
from pwb.datasets import prepared_cache as pc
from pwb.datasets import revisions as rv

from _synthetic import offline, panel, walk

ORG = "paperswithbacktest/"
OLD = "6feec987" + "a" * 32
NEW = "523816a2" + "b" * 32
MID = "09ec9735" + "c" * 32


class Idle(BaseStrategy):
    params = (("indicator_cls", None), ("indicator_kwargs", None))


class _NotFound(HfHubHTTPError):
    """A Hub that answered 404 (built without a real HTTP response)."""

    def __init__(self, message):
        Exception.__init__(self, message)


def _frame(value, months=("2020-01",)):
    return pd.DataFrame({
        "symbol": ["AAA", "BBB"] * len(months),
        "date": [f"{m}-15" for m in months for _ in range(2)],
        "value": [float(value)] * (2 * len(months)),
    })


class FakeHub:
    """``{repo name: [(sha, {file: frame}), ...]}``, the last commit being the latest."""

    def __init__(self, root, repos):
        self.root = root
        self.repos = repos
        self.downloads = []   # (repo name, file, revision)
        self.infos = []       # (repo name, revision)
        for name, commits in repos.items():
            for sha, files in commits:
                for fname, frame in files.items():
                    path = os.path.join(root, name, "snapshots", sha, fname)
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    frame.to_parquet(path)

    def _commit(self, repo_id, revision):
        commits = self.repos[repo_id.removeprefix(ORG)]
        if revision is None:
            return commits[-1]
        for sha, files in commits:
            if sha == revision:
                return sha, files
        raise _NotFound(f"404: revision {revision} of {repo_id}")

    def api(self, token=None):
        hub = self

        class Api:
            def dataset_info(self, repo_id, revision=None, files_metadata=False, **kw):
                hub.infos.append((repo_id.removeprefix(ORG), revision))
                sha, files = hub._commit(repo_id, revision)
                siblings = [SimpleNamespace(rfilename=f, size=1, lfs=None) for f in files]
                return SimpleNamespace(sha=sha, siblings=siblings)

            def list_repo_commits(self, repo_id, repo_type=None):
                return [SimpleNamespace(commit_id=sha) for sha, _ in hub.repos[repo_id.removeprefix(ORG)]]

        return Api()

    def download(self, repo_id=None, filename=None, revision=None, **kw):
        name = repo_id.removeprefix(ORG)
        self.downloads.append((name, filename, revision))
        sha, files = self._commit(repo_id, revision)
        return os.path.join(self.root, name, "snapshots", sha, filename)


class _Case(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="pwb-revisions-")
        self.cache = os.path.join(self.tmp, "hub-cache")
        os.makedirs(self.cache)
        self.hub = FakeHub(self.tmp, {
            "Fund-Quarterly": [(OLD, {"data/train-00000-of-00001.parquet": _frame(0.2)}),
                               (NEW, {"data/train-00000-of-00001.parquet": _frame(0.9)})],
            "Other-Table": [(MID, {"data/train-00000-of-00001.parquet": _frame(7.0)})],
            "Monthly-Price": [
                (OLD, {f"data/train-2020-{m:02d}.parquet": _frame(1.0, (f"2020-{m:02d}",)) for m in (1, 2, 3)}),
                (NEW, {f"data/train-2020-{m:02d}.parquet": _frame(2.0, (f"2020-{m:02d}",)) for m in (1, 2, 3, 4)}),
            ],
        })
        self.patches = [
            mock.patch.dict(os.environ, {"HF_ACCESS_TOKEN": "x", "PWB_HF_OFFLINE": "0", "HF_HUB_OFFLINE": "0"}),
            mock.patch.object(ds, "_get_pwb_api_key", return_value=None),
            mock.patch.object(ds, "HfApi", side_effect=self.hub.api),
            mock.patch.object(ds, "hf_hub_download", side_effect=self.hub.download),
            mock.patch.object(ds, "HF_HUB_CACHE", self.cache),
        ]
        for p in self.patches:
            p.start()
        os.environ.pop(rv.ENV_VAR, None)
        for state in (ds._HUB_SNAPSHOTS, ds._PIN_SHAS, ds._API_PINNED_INDEXES):
            state.clear()
        ds._READ_MEMO.clear()
        pc.reset_process_state()
        rv.clear_log()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        ds._READ_MEMO.clear()
        rv.clear_log()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def load(self, name="Fund-Quarterly", **kw):
        with contextlib.redirect_stdout(io.StringIO()):
            return ds.load_dataset(name, **kw)


class JournalTest(_Case):
    def test_each_dataset_read_is_logged_with_its_commit(self):
        self.load("Fund-Quarterly")
        self.load("Other-Table")
        self.assertEqual(rv.read_log(), {"Fund-Quarterly": NEW, "Other-Table": MID})

    def test_a_memoised_read_is_logged_again(self):
        self.load("Fund-Quarterly")
        rv.clear_log()
        self.load("Fund-Quarterly")
        self.assertEqual(rv.read_log(), {"Fund-Quarterly": NEW})

    def test_run_report_exports_the_log_and_the_summary_prints_it(self):
        seen = []

        class Reads(BaseStrategy):
            params = (("indicator_cls", None), ("indicator_kwargs", None))

            def __init__(self):
                super().__init__()
                frame = ds.load_dataset("Fund-Quarterly")
                seen.append(float(frame["value"].iloc[0]))

            def next(self):
                super().next()
                if len(self) == 1:
                    self.order_target_percent(self.datas[0], target=seen[-1])

        prices = panel({"AAA": walk(np.random.default_rng(1), 50.0, 0.0003, 0.01, 60)})
        out = io.StringIO()
        with offline(prices), contextlib.redirect_stdout(out):
            strategy = be.run_strategy(None, {}, Reads, {}, ["AAA"], "2020-01-01", 100_000.0,
                                       broker_kwargs={"commission": 0.0005})
        self.assertEqual(strategy.run_report["input_revisions"], {"Fund-Quarterly": NEW})
        self.assertEqual(strategy.run_report["dataset_pins"],
                         {"requested": {}, "unused": [], "mismatched": []})
        self.assertIn(f'Input revisions: {{"Fund-Quarterly": "{NEW}"}}', out.getvalue())
        # the log is the run's: the next run starts from nothing
        self.assertEqual(rv.read_log(), {})


    def test_a_run_that_raises_does_not_leave_its_reads_to_the_next(self):
        class Fails(BaseStrategy):
            params = (("indicator_cls", None), ("indicator_kwargs", None))

            def __init__(self):
                super().__init__()
                ds.load_dataset("Fund-Quarterly")
                raise RuntimeError("boom")

        prices = panel({"AAA": walk(np.random.default_rng(1), 50.0, 0.0003, 0.01, 60)})
        with offline(prices), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(RuntimeError):
                be.run_strategy(None, {}, Fails, {}, ["AAA"], "2020-01-01", 100_000.0)
        self.assertEqual(rv.read_log(), {})


class PinTest(_Case):
    def test_environment_pin_reads_the_old_commit(self):
        self.assertEqual(float(self.load()["value"].iloc[0]), 0.9)
        rv.clear_log()
        with mock.patch.dict(os.environ, {rv.ENV_VAR: "Fund-Quarterly=6feec987"}):
            frame = self.load()
        self.assertEqual(float(frame["value"].iloc[0]), 0.2)
        self.assertEqual(rv.read_log(), {"Fund-Quarterly": OLD})
        self.assertEqual(self.hub.downloads[-1], ("Fund-Quarterly", "data/train-00000-of-00001.parquet", OLD))
        # lifted: the latest again
        self.assertEqual(float(self.load()["value"].iloc[0]), 0.9)

    def test_the_prepared_cache_does_not_answer_with_a_revision_read_before_the_pin(self):
        repo = ORG + "Fund-Quarterly"
        self.load()
        self.assertEqual(pc._resolve("hub", repo), NEW)
        with rv.pinned({"Fund-Quarterly": "6feec987"}):
            self.assertEqual(pc._resolve("hub", repo), OLD)
        self.assertEqual(pc._resolve("hub", repo), NEW)

    def test_a_dataset_that_is_not_listed_reads_the_latest(self):
        with mock.patch.dict(os.environ, {rv.ENV_VAR: "Fund-Quarterly=6feec987"}):
            self.load("Other-Table")
            self.load("Fund-Quarterly")
        self.assertEqual(rv.read_log(), {"Fund-Quarterly": OLD, "Other-Table": MID})
        self.assertEqual({(n, r) for n, _, r in self.hub.downloads},
                         {("Other-Table", MID), ("Fund-Quarterly", OLD)})

    def test_full_hash_org_prefix_in_the_name_and_several_pins(self):
        text = f"paperswithbacktest/Fund-Quarterly={OLD}, Other-Table={MID[:10]}"
        with mock.patch.dict(os.environ, {rv.ENV_VAR: text}):
            self.load()
            self.load("Other-Table")
        self.assertEqual(rv.read_log(), {"Fund-Quarterly": OLD, "Other-Table": MID})

    def test_run_strategy_pins_for_the_run_only_and_wins_over_the_environment(self):
        seen = []

        class Reads(BaseStrategy):
            params = (("indicator_cls", None), ("indicator_kwargs", None))

            def __init__(self):
                super().__init__()
                seen.append(float(ds.load_dataset("Fund-Quarterly")["value"].iloc[0]))

            def next(self):
                super().next()
                if len(self) == 1:
                    self.order_target_percent(self.datas[0], target=seen[-1])

        prices = panel({"AAA": walk(np.random.default_rng(1), 50.0, 0.0003, 0.01, 60)})

        def run(**kw):
            with offline(prices), contextlib.redirect_stdout(io.StringIO()):
                return be.run_strategy(None, {}, Reads, {}, ["AAA"], "2020-01-01", 100_000.0,
                                       broker_kwargs={"commission": 0.0005}, **kw)

        latest = run()
        pinned = run(dataset_revisions={"Fund-Quarterly": "6feec987"})
        again = run(dataset_revisions={"Fund-Quarterly": OLD})
        self.assertEqual(seen, [0.9, 0.2, 0.2])
        self.assertEqual(latest.run_report["input_revisions"], {"Fund-Quarterly": NEW})
        self.assertEqual(pinned.run_report["input_revisions"], {"Fund-Quarterly": OLD})
        self.assertEqual(pinned.run_report["dataset_pins"]["requested"], {"Fund-Quarterly": "6feec987"})
        self.assertEqual(pinned.run_report["dataset_pins"]["unused"], [])
        navs = lambda s: [row["value"] for row in s.log_data]  # noqa: E731
        self.assertNotEqual(navs(latest), navs(pinned))
        self.assertEqual(navs(pinned), navs(again))
        # the pin ended with the run
        self.assertEqual(rv.effective(), {})
        with mock.patch.dict(os.environ, {rv.ENV_VAR: f"Fund-Quarterly={NEW[:8]}"}):
            argument_wins = run(dataset_revisions={"Fund-Quarterly": "6feec987"})
        self.assertEqual(argument_wins.run_report["input_revisions"], {"Fund-Quarterly": OLD})

    def test_a_pin_no_load_used_is_reported(self):
        prices = panel({"AAA": walk(np.random.default_rng(1), 50.0, 0.0003, 0.01, 60)})
        out = io.StringIO()
        with offline(prices), contextlib.redirect_stdout(out):
            strategy = be.run_strategy(None, {}, Idle, {}, ["AAA"],
                                       "2020-01-01", 100_000.0, broker_kwargs={"commission": 0.0005},
                                       dataset_revisions={"Fund-Quartrly": "6feec987"})
        self.assertEqual(strategy.run_report["dataset_pins"]["unused"], ["Fund-Quartrly"])
        self.assertIn("dataset pins not honoured", out.getvalue())

    def test_shards_of_a_window_come_from_the_pinned_commit(self):
        with mock.patch.dict(os.environ, {rv.ENV_VAR: "Monthly-Price=6feec987"}):
            frame = self.load("Monthly-Price", start="2020-02-01", end="2020-03-31")
        self.assertEqual(sorted(frame["date"].astype(str).unique()), ["2020-02-15", "2020-03-15"])
        self.assertEqual(set(frame["value"]), {1.0})
        files = {f for _, f, _ in self.hub.downloads}
        self.assertLessEqual({"data/train-2020-02.parquet", "data/train-2020-03.parquet"}, files)
        self.assertNotIn("data/train-2020-04.parquet", files)
        self.assertEqual({r for _, _, r in self.hub.downloads}, {OLD})
        # the latest commit has a month the old one lacks
        self.load("Monthly-Price", start="2020-04-01", end="2020-04-30")
        self.assertEqual(self.hub.downloads[-1], ("Monthly-Price", "data/train-2020-04.parquet", NEW))
        with mock.patch.dict(os.environ, {rv.ENV_VAR: "Monthly-Price=6feec987"}):
            self.assertTrue(self.load("Monthly-Price", start="2020-04-01", end="2020-04-30").empty)

    def test_prefix_found_in_the_hub_cache_offline(self):
        for sha in (OLD, NEW):
            base = os.path.join(self.cache, "datasets--paperswithbacktest--Fund-Quarterly", "snapshots", sha)
            os.makedirs(os.path.join(base, "data"))
            open(os.path.join(base, "data", "train-00000-of-00001.parquet"), "wb").close()
        with mock.patch.dict(os.environ, {rv.ENV_VAR: "Fund-Quarterly=6feec9", "PWB_HF_OFFLINE": "1"}):
            with self.assertRaises(rv.DatasetRevisionError):  # six digits: too short
                self.load()
        with mock.patch.dict(os.environ, {rv.ENV_VAR: "Fund-Quarterly=6feec98", "PWB_HF_OFFLINE": "1"}):
            frame = self.load()
        self.assertEqual(float(frame["value"].iloc[0]), 0.2)
        self.assertEqual(self.hub.infos, [])  # not one request
        self.assertEqual(rv.read_log(), {"Fund-Quarterly": OLD})


class UnknownRevisionTest(_Case):
    def assertRaisesNoDownload(self, text, name="Fund-Quarterly", message=None):
        with mock.patch.dict(os.environ, {rv.ENV_VAR: text}):
            with self.assertRaises(rv.DatasetRevisionError) as caught:
                self.load(name)
        self.assertEqual(self.hub.downloads, [])  # never a fall back to the latest
        if message:
            self.assertIn(message, str(caught.exception))

    def test_unknown_prefix(self):
        self.assertRaisesNoDownload("Fund-Quarterly=deadbeef", message="no such commit")

    def test_unknown_full_hash(self):
        self.assertRaisesNoDownload("Fund-Quarterly=" + "d" * 40, message="cannot be read from the Hub")

    def test_unknown_revision_offline_without_a_snapshot(self):
        with mock.patch.dict(os.environ, {"PWB_HF_OFFLINE": "1"}):
            self.assertRaisesNoDownload("Fund-Quarterly=6feec987", message="not in the Hub cache")

    def test_ambiguous_prefix(self):
        twin = "6feec987" + "e" * 32
        self.hub.repos["Fund-Quarterly"].insert(1, (twin, {"data/train-00000-of-00001.parquet": _frame(0.5)}))
        self.assertRaisesNoDownload("Fund-Quarterly=6feec987", message="ambiguous")
        with mock.patch.dict(os.environ, {rv.ENV_VAR: "Fund-Quarterly=6feec987a"}):
            self.assertEqual(float(self.load()["value"].iloc[0]), 0.2)

    def test_malformed_pins(self):
        for text in ("Fund-Quarterly", "Fund-Quarterly=", "=6feec987", "Fund-Quarterly=xyz1234",
                     "Fund-Quarterly=6feec98" + "0" * 40):
            with self.subTest(text=text), mock.patch.dict(os.environ, {rv.ENV_VAR: text}):
                with self.assertRaises(rv.DatasetRevisionError):
                    self.load()
        with self.assertRaises(rv.DatasetRevisionError):
            with rv.pinned({"Fund-Quarterly": "123"}):
                pass
        with self.assertRaises(rv.DatasetRevisionError):
            with rv.pinned(["Fund-Quarterly"]):
                pass

    def test_a_hub_that_does_not_answer_uses_the_cached_snapshot_of_the_pin(self):
        base = os.path.join(self.cache, "datasets--paperswithbacktest--Fund-Quarterly", "snapshots", OLD)
        os.makedirs(os.path.join(base, "data"))
        open(os.path.join(base, "data", "train-00000-of-00001.parquet"), "wb").close()
        api = mock.Mock()
        api.return_value.dataset_info.side_effect = ConnectionError("no network")
        with mock.patch.object(ds, "HfApi", api), \
             mock.patch.dict(os.environ, {rv.ENV_VAR: "Fund-Quarterly=6feec987"}):
            frame = self.load()
        self.assertEqual(float(frame["value"].iloc[0]), 0.2)


class CostTableTest(_Case):
    def setUp(self):
        super().setUp()
        self.hub.repos["Costs"] = [
            (OLD, {"data/train-00000-of-00001.parquet": pd.DataFrame({"symbol": ["AAA"], "year": [2020], "spread_bps": [4.0]})}),
            (NEW, {"data/train-00000-of-00001.parquet": pd.DataFrame({"symbol": ["AAA"], "year": [2020], "spread_bps": [8.0]})}),
        ]
        for sha, files in self.hub.repos["Costs"]:
            for fname, frame in files.items():
                path = os.path.join(self.tmp, "Costs", "snapshots", sha, fname)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                frame.to_parquet(path)
        self.saved = (commission._PARAMS_CACHE, commission._VINTAGE_CACHE)
        commission._PARAMS_CACHE = commission._VINTAGE_CACHE = None
        self.extra = [
            mock.patch("huggingface_hub.hf_hub_download", side_effect=self.hub.download),
            mock.patch("huggingface_hub.list_repo_files",
                       side_effect=lambda repo_id, **kw: list(self.hub._commit(repo_id, None)[1])),
            mock.patch.dict(os.environ, {"PWB_API_KEY": ""}),
        ]
        for p in self.extra:
            p.start()

    def tearDown(self):
        for p in reversed(self.extra):
            p.stop()
        commission._PARAMS_CACHE, commission._VINTAGE_CACHE = self.saved
        super().tearDown()

    def spread(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return commission.load_cost_params(ORG + "Costs")

    def test_cost_table_is_read_at_the_pinned_commit_and_logged(self):
        self.assertEqual(self.spread(), {("AAA", 2020): 8.0})
        self.assertEqual(rv.read_log()["Costs"], NEW)
        with rv.pinned({"Costs": "6feec987"}):
            self.assertEqual(self.spread(), {("AAA", 2020): 4.0})
            self.assertEqual(rv.read_log()["Costs"], OLD)
        self.assertEqual(self.spread(), {("AAA", 2020): 8.0})  # the pin ended: read again

    def test_an_unknown_pin_is_an_error_not_a_roll_fallback(self):
        with rv.pinned({"Costs": "deadbeef"}):
            with self.assertRaises(rv.DatasetRevisionError):
                self.spread()


class MemoisedReadsTest(CostTableTest):
    """A table read once per process still answers the next run, and its journal."""

    def test_a_memoised_cost_table_is_journalled_again_by_the_next_run(self):
        self.spread()
        rv.clear_log()  # the first run ended
        with contextlib.redirect_stdout(io.StringIO()):
            commission.load_cost_params(ORG + "Costs")  # answered from the process memo
        self.assertEqual(rv.read_log(), {"Costs": NEW})

    def test_a_memo_hit_counts_as_a_use_of_its_pin(self):
        with rv.pinned({"Costs": "6feec987"}):
            self.spread()
            rv.clear_log()
            self.spread()
            self.assertEqual(rv.pin_report()["unused"], [])
            self.assertEqual(rv.read_log(), {"Costs": OLD})

    def test_the_prepared_cache_does_not_resolve_a_table_read_before_the_pin(self):
        repo = ORG + "Costs"
        saved = dict(pc._TABLE_LOADERS)
        pc.register_table(repo, lambda: commission.load_cost_params(repo))
        try:
            self.spread()
            self.assertEqual(pc._resolve("table", repo), NEW)
            with rv.pinned({"Costs": "6feec987"}):
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(pc._resolve("table", repo), OLD)
        finally:
            pc._TABLE_LOADERS.clear()
            pc._TABLE_LOADERS.update(saved)

    def test_the_point_in_time_universe_follows_the_pins(self):
        from pwb.datasets import pit_universe

        frame = lambda v: pd.DataFrame({"date": ["2020-01-15"], "symbol": ["AAA"], "rank": [v]})
        self.hub.repos[pit_universe.DATASET] = [(OLD, {"data/train-00000-of-00001.parquet": frame(1)}),
                                                (NEW, {"data/train-00000-of-00001.parquet": frame(2)})]
        for sha, files in self.hub.repos[pit_universe.DATASET]:
            for fname, fr in files.items():
                path = os.path.join(self.tmp, pit_universe.DATASET, "snapshots", sha, fname)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                fr.to_parquet(path)
        saved = dict(pit_universe._cache)
        pit_universe._cache.clear()
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(int(pit_universe.load_pit_universe()["rank"].iloc[0]), 2)
                rv.clear_log()
                self.assertEqual(int(pit_universe.load_pit_universe()["rank"].iloc[0]), 2)
                self.assertEqual(rv.read_log(), {pit_universe.DATASET: NEW})  # memo hit, journalled
                with rv.pinned({pit_universe.DATASET: "6feec987"}):
                    self.assertEqual(int(pit_universe.load_pit_universe()["rank"].iloc[0]), 1)
                self.assertEqual(int(pit_universe.load_pit_universe()["rank"].iloc[0]), 2)
        finally:
            pit_universe._cache.clear()
            pit_universe._cache.update(saved)


class ApiPathTest(_Case):
    """A subscriber key: the file list is asked at the pinned commit, and must come back at it."""

    def setUp(self):
        super().setUp()
        self.extra = [
            mock.patch.object(ds, "_get_pwb_api_key", return_value="key"),
            mock.patch.dict(os.environ, {"PWB_API_HUB_INDEX": "1", "PWB_CACHE_DIR": self.tmp}),
        ]
        for p in self.extra:
            p.start()
        ds._API_INDEXES.clear()

    def tearDown(self):
        for p in reversed(self.extra):
            p.stop()
        ds._API_INDEXES.clear()
        super().tearDown()

    def url(self, revision):
        q = f"?revision={revision}" if revision else ""
        return f"https://data.example/v1/datasets/Fund-Quarterly/data/train-00000-of-00001.parquet{q}"

    def read(self, listed):
        calls = []

        def listing(name, split, key, revision=None):
            calls.append(revision)
            if isinstance(listed, Exception):
                raise listed
            return [self.url(listed if revision else None)]

        def fetch(name, urls, index, root):
            return [os.path.join(self.tmp, "Fund-Quarterly", "snapshots", OLD, "data/train-00000-of-00001.parquet")]

        with mock.patch.object(ds, "_api_listing", side_effect=listing), \
             mock.patch.object(ds, "_api_fetch_all", side_effect=fetch), \
             mock.patch.dict(os.environ, {rv.ENV_VAR: "Fund-Quarterly=6feec987"}), \
             contextlib.redirect_stdout(io.StringIO()):
            return ds.load_dataset("Fund-Quarterly"), calls

    def test_the_listing_is_asked_at_the_pinned_commit(self):
        frame, calls = self.read(OLD)
        self.assertEqual(calls, [OLD])
        self.assertEqual(float(frame["value"].iloc[0]), 0.2)
        self.assertEqual(rv.read_log(), {"Fund-Quarterly": OLD})

    def test_an_api_that_answers_another_commit_is_an_error(self):
        with mock.patch.dict(os.environ, {"HF_ACCESS_TOKEN": ""}), \
                self.assertRaises(rv.DatasetRevisionError):
            self.read(NEW)

    def test_with_a_hub_token_the_pinned_commit_is_then_read_from_the_hub(self):
        with self.assertWarns(UserWarning):
            frame, _ = self.read(NEW)
        self.assertEqual(float(frame["value"].iloc[0]), 0.2)
        self.assertEqual(rv.read_log(), {"Fund-Quarterly": OLD})

    def test_an_api_that_cannot_serve_the_commit_does_not_fall_back_to_the_latest(self):
        with self.assertRaises(RuntimeError):
            self.read(RuntimeError("400 unknown revision"))


if __name__ == "__main__":
    unittest.main()
