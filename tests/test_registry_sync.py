"""Sending the outbox, and the payload format shared with the site.

``fixtures/registry_payloads.json`` holds payloads written by this client. The website keeps a
byte-identical copy (``tests/fixtures/registryPayloads.json``) that its API must accept, and both
test suites pin the same SHA-256. After a change of format, regenerate with
``python tests/test_registry_sync.py --write-fixture``, copy the file to the website and update
the hash on both sides.
"""

import contextlib
import hashlib
import io
import json
import os
import sys
import threading
import unittest
import urllib.error
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent))

from pwb import registry
from pwb.registry import cli, sync

from test_registry import Base, returns

FIXTURE = Path(__file__).parent / "fixtures" / "registry_payloads.json"
FIXTURE_SHA256 = "68bc0e5e32759506bd7bd12005f5202c57a50e7483e4886f8ef20820df2e2962"
KEY = "SENTINEL-key-0123456789"
URL = "https://paperswithbacktest.com/api/v1/me/registry/runs"


def shape(value):
    """Keys and kinds of a payload, whatever its values."""
    if isinstance(value, dict):
        return {key: shape(item) for key, item in value.items()}
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return "number"
    return type(value).__name__


class Scenarios(Base):
    def payloads(self):
        """Every form of payload, written by the real client."""
        runs = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            registry.save_book("book", returns(9), path=self.project)
            self.configure("send: {config: yes}\nbook: book\n"
                           "selection: {trials: 1000, sharpe_std: 0.5}\n")
            asked = registry.question("Does the lookback matter?", path=self.project)
            for seed, config in ((0, {"lookback": 252, "weights": [1, 2]}), (1, {"lookback": 126})):
                run = self.declare(config, name=f"full-{seed}", question=asked)
                run.log(returns(seed), verdict="rejected" if seed else None)
                runs.append(run)
            duplicate = self.declare({"lookback": 126}, name="again")
            duplicate.log(returns(1))
            self.configure("")  # the defaults: config masked, no book
            masked = self.declare({"a": 1})
            masked.log(returns(2, months=24))  # too short for a Deflated Sharpe ratio
            self.configure("send: {metrics: no}\n")
            hidden = self.declare({"b": 1})
            hidden.log(returns(3), verdict="inconclusive")
            late = self.declare({"d": 1})
            late.log(returns(4))
            late.set_verdict("passed")
            self.configure("send: {series: yes}\n")
            charted = self.declare({"e": 1})
            charted.log(returns(5), benchmark=returns(6), stress={"costs x2": returns(7)})
            charted.check("costs", True)
            waiting = registry.init({"c": 1}, "why", "fails", no_question=True, path=self.project)
        runs += [duplicate, masked, hidden, late, charted]
        found = [self.outbox(r.id, kind) for r in runs for kind in ("declaration", "result")]
        found.append(self.outbox(late.id, "verdict"))
        found.append(self.outbox(charted.id, "check-costs"))
        return found + [self.outbox(waiting.id, "declaration")]


class Format(Scenarios):
    def test_the_fixture_is_the_one_the_site_accepts(self):
        self.assertEqual(hashlib.sha256(FIXTURE.read_bytes()).hexdigest(), FIXTURE_SHA256)

    def test_the_client_still_writes_the_format_of_the_fixture(self):
        fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
        self.assertEqual([shape(p) for p in self.payloads()], [shape(p) for p in fixture])


class Response(io.BytesIO):
    status = 201


class Push(Base):
    def setUp(self):
        super().setUp()
        patcher = mock.patch.dict(os.environ, {"PWB_API_KEY": KEY})
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("PWB_API_URL", None)
        self.requests = []
        self.answers = {}  # payload type -> status, or an exception
        patcher = mock.patch.object(sync, "_open", self.open)
        patcher.start()
        self.addCleanup(patcher.stop)

    def open(self, request, timeout):
        self.requests.append(request)
        answer = self.answers.get(json.loads(request.data)["type"], 201)
        if isinstance(answer, Exception):
            raise answer
        if answer >= 300:
            raise urllib.error.HTTPError(request.full_url, answer, "x", {},
                                         io.BytesIO(json.dumps({"error": f"no {KEY}"}).encode()))
        return Response(b"{}")

    def sent_types(self):
        return [json.loads(r.data)["type"] for r in self.requests]

    def logged(self, config=None):
        run = self.declare(config)
        run.log(returns(len(self.requests)))
        return run

    def home_files(self):
        return b"".join(p.read_bytes() for p in (self.tmp / "home").rglob("*") if p.is_file())

    def test_nothing_is_sent_without_being_asked(self):
        self.logged()
        self.assertEqual(self.requests, [])

    def test_push_sends_the_outbox_files_unchanged_declaration_first(self):
        run = self.logged()
        report = registry.push()
        self.assertEqual(self.sent_types(), ["declaration", "result"])
        self.assertEqual((len(report["sent"]), report["pending"]), (2, 0))
        for request, kind in zip(self.requests, ("declaration", "result")):
            path = self.tmp / "home/outbox" / f"{run.id}.{kind}.json"
            self.assertEqual(request.data, path.read_bytes())
            self.assertEqual(request.full_url, URL)
            self.assertEqual(request.get_header("X-api-key"), KEY)
        self.assertEqual(registry.push()["sent"], [])
        self.assertEqual(len(self.requests), 2)

    def test_a_verdict_is_sent_after_its_result(self):
        run = self.logged()
        run.set_verdict("rejected")
        registry.push()
        self.assertEqual(self.sent_types(), ["declaration", "result", "verdict"])

    def test_a_condition_is_sent_after_its_result_and_again_when_it_changes(self):
        run = self.logged()
        run.check("paper", False)
        registry.push()
        run.check("paper", True)
        registry.push()
        self.assertEqual(self.sent_types(), ["declaration", "result", "check", "check"])

    def test_only_outbox_payloads_are_sent(self):
        self.logged()
        outbox = self.tmp / "home/outbox"
        (outbox / "notes.json").write_text('{"type": "secret"}')
        (outbox / ".tmp-abc").write_text("partial")
        registry.push()
        self.assertEqual(len(self.requests), 2)

    def test_the_key_is_never_written_or_shown(self):
        self.configure("sync: yes\n")
        self.answers["declaration"] = 403
        out = io.StringIO()
        with warnings.catch_warnings(record=True) as caught, \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            warnings.simplefilter("always")
            self.logged()
            cli.main(["push"])
            self.answers["declaration"] = ValueError(f"Invalid header value {KEY}")
            cli.main(["push"])
            self.answers["declaration"] = 500
            cli.main(["push"])
        shown = out.getvalue() + "".join(str(w.message) for w in caught)
        self.assertTrue(caught)
        self.assertNotIn(KEY, shown)
        self.assertNotIn(KEY.encode(), self.home_files())

    def test_a_refused_key_says_so(self):
        self.logged()
        self.answers["declaration"] = 401
        self.assertIn("API key was refused", str(registry.push()["failed"]))

    def test_offline_loses_nothing_and_a_later_push_sends(self):
        self.configure("sync: yes\n")
        offline = urllib.error.URLError("unreachable")
        self.answers = {"declaration": offline, "result": offline}
        with self.assertWarns(registry.SyncWarning):
            run = self.logged()
        self.assertEqual(run.result["run_id"], run.id)
        self.assertNotIn("result", self.sent_types())  # never before its declaration
        self.answers = {}
        self.assertEqual(len(registry.push()["sent"]), 2)

    def test_sync_sends_the_declaration_before_the_result_exists(self):
        self.configure("sync: yes\n")
        run = self.declare()
        self.assertEqual(self.sent_types(), ["declaration"])
        run.log(returns())
        self.assertEqual(self.sent_types(), ["declaration", "result"])

    def test_sync_leaves_the_projects_without_it_alone_and_retries_the_others(self):
        private = self.logged({"p": 1})
        self.configure("sync: yes\n")
        self.answers["declaration"] = urllib.error.URLError("down")
        with self.assertWarns(registry.SyncWarning):
            first = self.declare({"a": 1})
        self.answers = {}
        self.requests.clear()
        second = self.declare({"b": 1})
        ids = {json.loads(r.data)["run_id"] for r in self.requests}
        self.assertEqual(ids, {first.id, second.id})
        self.assertNotIn(private.id, ids)

    def test_a_refused_file_does_not_stop_the_others_nor_repeat_with_sync(self):
        self.configure("sync: yes\n")
        self.answers["declaration"] = 409
        with self.assertWarns(registry.SyncWarning):
            self.declare({"a": 1})
        self.answers = {}
        self.requests.clear()
        self.declare({"b": 1})
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(len(registry.push()["sent"]), 1)  # an explicit push tries it again

    def test_server_error_stops_and_keeps_everything(self):
        self.logged({"a": 1})
        self.logged({"b": 1})
        self.requests.clear()
        self.answers["declaration"] = 503
        report = registry.push()
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(report["pending"], 4)

    def test_https_only_and_a_key_is_required(self):
        self.logged()
        for url in ("http://paperswithbacktest.com", "https://u:p@example.org", "file:///etc"):
            with mock.patch.dict(os.environ, {"PWB_API_URL": url}):
                with self.assertRaises(registry.RegistryError):
                    registry.push()
        for key in ("", "two\nlines"):
            with mock.patch.dict(os.environ, {"PWB_API_KEY": key}):
                with self.assertRaises(registry.RegistryError):
                    registry.push()
        self.assertEqual(self.requests, [])

    def test_a_missing_key_does_not_break_a_run(self):
        self.configure("sync: yes\n")
        del os.environ["PWB_API_KEY"]
        with self.assertWarns(registry.SyncWarning):
            self.logged()

    def test_cli_push_by_project(self):
        run = self.logged()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(cli.main(["push", "--project", "other"]), 0)
            self.assertEqual(self.requests, [])
            self.assertEqual(cli.main(["push", "--project", "allocation"]), 0)
        self.assertEqual({json.loads(r.data)["run_id"] for r in self.requests}, {run.id})
        self.assertIn("2 sent, 0 waiting", out.getvalue())

    def test_sync_must_be_yes_or_no(self):
        self.configure("sync: always\n")
        with self.assertRaises(registry.ConfigError):
            self.declare()


class Redirect(unittest.TestCase):
    def test_the_key_does_not_follow_a_redirect(self):
        seen = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                seen.append(self.path)
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(302)
                self.send_header("Location", "/elsewhere")
                self.send_header("Content-Length", "0")
                self.end_headers()

            do_GET = do_POST

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.addCleanup(server.server_close)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        with mock.patch.dict(os.environ, {"no_proxy": "*"}):
            status, _ = sync._post(f"http://127.0.0.1:{server.server_port}/x", KEY, b"{}", 5)
        self.assertEqual((status, seen), (302, ["/x"]))


if __name__ == "__main__":
    if sys.argv[1:] == ["--write-fixture"]:
        case = Scenarios("payloads")
        case.setUp()
        FIXTURE.parent.mkdir(exist_ok=True)
        FIXTURE.write_text(json.dumps(case.payloads(), indent=1, sort_keys=True) + "\n",
                           encoding="utf-8")
        case.doCleanups()
        print(hashlib.sha256(FIXTURE.read_bytes()).hexdigest())
    else:
        unittest.main()
