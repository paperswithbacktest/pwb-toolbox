"""``push_returns``: the body the site expects, and what an error may say."""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd

from pwb import registry
from pwb.registry import cli, experiments, journal
from pwb.registry.errors import RegistryError

from test_registry import returns

KEY = "SENTINEL-key-0123456789"
URL = "https://paperswithbacktest.com/api/v1/me/experiments/versions"


class Answer:
    status = 201

    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, n=-1):
        return json.dumps(self.payload).encode()


def http_error(code, message):
    body = io.BytesIO(json.dumps({"error": message}).encode())
    return urllib.error.HTTPError(URL, code, "x", {}, body)


class PushReturns(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.dict(os.environ, {"PWB_API_KEY": KEY})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.sent = []

    def open_with(self, outcome):
        def fake(request, timeout):
            self.sent.append(request)
            if isinstance(outcome, Exception):
                raise outcome
            return Answer(outcome)

        return mock.patch.object(experiments.sync, "_open", fake)

    def test_the_body_and_the_header(self):
        series = returns(seed=3, months=30)
        answer = {"status": "created", "version": 1, "experiment": "PAA", "points": 30,
                  "period": {"start": "2015-01", "end": "2017-06"}, "warnings": []}
        with self.open_with(answer):
            out = experiments.push_returns("PAA", series, commit="E322AB7", label="published", untried=4)
        self.assertEqual(out["version"], 1)
        request = self.sent[0]
        self.assertEqual(request.full_url, URL)
        self.assertEqual(request.get_header("X-api-key"), KEY)
        body = json.loads(request.data)
        self.assertEqual(body["experiment"], "PAA")
        self.assertEqual(body["commit"], "e322ab7")
        self.assertEqual((body["benchmark"], body["untried"], body["label"]), ("SPY", 4, "published"))
        self.assertEqual(len(body["returns"]), 30)
        self.assertEqual(body["returns"][0][0], "2015-01")
        self.assertAlmostEqual(body["returns"][0][1], float(series.iloc[0]))
        self.assertNotIn(KEY, request.data.decode())

    def test_a_list_of_pairs_is_accepted(self):
        pairs = [(f"2015-{m:02d}", 0.01) for m in range(1, 13)]
        with self.open_with({"status": "created"}):
            experiments.push_returns("x", pairs, commit="abcdef0")
        self.assertEqual(json.loads(self.sent[0].data)["returns"][1], ["2015-02", 0.01])

    def test_errors_name_the_rule_and_never_quote_a_value_or_the_key(self):
        series = returns(seed=5, months=30)
        secret = f"{float(series.iloc[3])!r}"
        for code, message, expected in [
            (400, f"returns row 4: a monthly return above 500 % looks like a unit mistake", "row 4"),
            (404, "Not Found", "switched off"),
            (401, "bad", "refused"),
            (409, f"x {KEY} y", "***"),
        ]:
            with self.open_with(http_error(code, message)):
                with self.assertRaises(RegistryError) as caught:
                    experiments.push_returns("PAA", series, commit="abcdef0")
            text = str(caught.exception)
            self.assertIn(expected, text)
            self.assertNotIn(KEY, text)
            self.assertNotIn(secret, text)

    def test_a_network_failure_says_its_type_only(self):
        with self.open_with(OSError(f"connection to {KEY} failed {returns(months=30).iloc[0]}")):
            with self.assertRaises(RegistryError) as caught:
                experiments.push_returns("PAA", returns(months=30), commit="abcdef0")
        self.assertIn("OSError", str(caught.exception))
        self.assertNotIn(KEY, str(caught.exception))

    def test_no_key_nothing_is_sent(self):
        with mock.patch.dict(os.environ, {"PWB_API_KEY": ""}), self.open_with({}):
            with self.assertRaises(RegistryError):
                experiments.push_returns("PAA", returns(months=30), commit="abcdef0")
        self.assertEqual(self.sent, [])

    def test_a_bad_benchmark_and_an_unindexed_series_are_refused_before_any_request(self):
        with self.open_with({}):
            with self.assertRaises(RegistryError):
                experiments.push_returns("PAA", returns(months=30), commit="abcdef0", benchmark="ACME")
            with self.assertRaises(RegistryError):
                experiments.push_returns("PAA", pd.Series([0.1] * 30), commit="abcdef0")
        self.assertEqual(self.sent, [])

    def test_the_command_prints_a_summary_without_the_returns(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "r.csv"
            series = returns(seed=9, months=30)
            series.rename("return").rename_axis("date").to_csv(path)
            answer = {"status": "exists", "version": 2, "experiment": "PAA", "points": 30,
                      "period": {"start": "2015-01", "end": "2017-06"}, "warnings": ["1 month of exactly zero at the start was removed"]}
            out = io.StringIO()
            with self.open_with(answer), contextlib.redirect_stdout(out):
                code = cli.main(["push-returns", "PAA", str(path), "--commit", "abcdef0", "--benchmark", "QQQ"])
        self.assertEqual(code, 0)
        self.assertIn("version 2 already pushed", out.getvalue())
        self.assertIn("warning: 1 month", out.getvalue())
        self.assertNotIn(f"{float(series.iloc[0])!r}", out.getvalue())
        self.assertEqual(json.loads(self.sent[0].data)["benchmark"], "QQQ")

    def test_exported_from_the_package(self):
        self.assertIs(registry.push_returns, experiments.push_returns)


if __name__ == "__main__":
    unittest.main()


class Unit(PushReturns):
    def test_the_unit_is_total_unless_asked(self):
        with self.open_with({"status": "created"}):
            experiments.push_returns("x", returns(months=30), commit="abcdef0")
            experiments.push_returns("x", returns(months=30), commit="abcdef0", unit="excess")
        self.assertEqual([json.loads(r.data)["unit"] for r in self.sent], ["total", "excess"])

    def test_a_bad_unit_is_refused_before_any_request(self):
        with self.open_with({}):
            with self.assertRaises(RegistryError):
                experiments.push_returns("x", returns(months=30), commit="abcdef0", unit="log")
        self.assertEqual(self.sent, [])

    def test_the_summary_says_above_cash(self):
        text = experiments.summary({"status": "created", "version": 1, "experiment": "PAA", "points": 30,
                                    "period": {"start": "a", "end": "b"}, "unit": "excess"})
        self.assertIn("above cash", text)

    def test_from_run_reads_series_commit_and_name_from_the_journal(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"PWB_HOME": tmp}):
            run = "3f6c4f5fdde1"
            values = [0.01 * ((-1) ** i) for i in range(30)]
            journal.append({"type": "declaration", "run_id": run, "commit": "30adeb0b97c6", "name": "paa-safe-cash"})
            journal.append({"type": "result", "run_id": run, "series": {"start": "2016-04", "returns": values, "benchmark": values}})
            found = experiments.from_run(run[:8])
            self.assertEqual((found["commit"], found["label"]), ("30adeb0b97c6", "paa-safe-cash"))
            self.assertEqual(len(found["returns"]), 30)
            self.assertEqual(found["returns"].index[0].strftime("%Y-%m"), "2016-04")
            with self.open_with({"status": "created"}), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["push-returns", "PAA", "--from-run", run]), 0)
                self.assertEqual(cli.main(["push-returns", "PAA", "--from-run", run, "--unit", "total"]), 1)
            body = json.loads(self.sent[0].data)
            self.assertEqual((body["unit"], body["commit"], body["label"]), ("excess", "30adeb0b97c6", "paa-safe-cash"))
            self.assertEqual(body["returns"][0], ["2016-04", values[0]])
            self.assertEqual(len(self.sent), 1)
            with self.assertRaises(RegistryError):
                experiments.from_run("ffffffffffff")
            with self.assertRaises(RegistryError):
                experiments.from_run("abc")
