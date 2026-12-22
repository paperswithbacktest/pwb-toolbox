import json
import os
import unittest
from unittest import mock

from pwb import registry
from pwb.registry import cli, journal, qa, sync

import test_registry
from test_registry import returns


class QuestionsTest(test_registry.Base):
    def setUp(self):
        super().setUp()
        self.configure("")

    def open(self, title="Does cash help?", **kwargs):
        return registry.question(title, path=self.project, **kwargs)

    def run_logged(self, seed=0):
        run = registry.init({"seed": seed}, "why", "fails", no_question=True, path=self.project)
        run.log(returns(seed))
        return run

    def outbox(self, q):
        path = journal.location() / "outbox" / f"{q.id}.question.json"
        return json.loads(path.read_text()) if path.exists() else None

    def test_nothing_of_a_question_is_written_to_the_outbox_by_default(self):
        q = self.open("SENTINEL idea")
        q.ask("SENTINEL sub", run=self.run_logged())
        q.close("SENTINEL conclusion")
        self.assertIsNone(self.outbox(q))
        for path in (journal.location() / "outbox").glob("*.json"):
            self.assertNotIn("SENTINEL", path.read_text())

    def test_sub_questions_answers_and_status(self):
        q = self.open()
        self.assertEqual(q.data["status"], "not_started")
        self.assertEqual(q.ask("Out of sample?"), 1)
        self.assertEqual(q.data["status"], "not_started")
        q.answer(1, "Yes over 2016-2020", run=self.run_logged())
        self.assertEqual(q.data["status"], "in_progress")  # its first run started it
        self.assertEqual(q.data["status_rev"], 0)
        q.close("No.")
        self.assertEqual((q.data["status"], q.data["conclusion"], q.data["status_rev"]), ("done", "No.", 1))
        with self.assertRaises(registry.RegistryError):
            q.answer(2, "x")
        with self.assertRaises(registry.RegistryError):
            q.ask("x", run="0" * 12)
        with self.assertRaises(registry.ConfigError):
            q.set_status("open")
        self.assertEqual(registry.history()["questions"][0]["title"], "Does cash help?")

    def test_a_status_chosen_by_the_client_is_not_changed_by_a_first_run(self):
        q = self.open(status="frozen")
        q.ask("x", run=self.run_logged())
        self.assertEqual(q.data["status"], "frozen")

    def test_payload_has_the_dsr_over_all_the_trials_and_follows_new_runs(self):
        self.configure("send: {questions: yes}\n")
        q = self.open()
        first = self.run_logged(1)
        q.ask("A?", run=first)
        before = self.outbox(q)
        self.assertEqual(before["trials"], 1)
        self.run_logged(2)
        after = self.outbox(q)
        self.assertEqual(after["trials"], 2)
        self.assertGreater(after["revision"], before["revision"])
        history = {r["run_id"]: r for r in registry.history()["runs"]}
        self.assertEqual(after["items"][0]["dsr"], history[first.id]["dsr_account_now"]["value"])
        self.assertEqual(after["account_dsr"], {i: r["dsr_account_now"]["value"] for i, r in history.items()})

    def test_no_dsr_when_metrics_are_not_sent(self):
        self.configure("send: {questions: yes, metrics: no}\n")
        q = self.open()
        q.ask("A?", run=self.run_logged())
        self.assertNotIn("dsr", self.outbox(q)["items"][0])

    def test_push_sends_the_question_after_its_runs(self):
        self.configure("send: {questions: yes}\n")
        q = self.open()
        q.ask("A?", run=self.run_logged())
        sent = []
        with mock.patch.dict(os.environ, {"PWB_API_KEY": "k"}), \
                mock.patch.object(sync, "_post", lambda url, key, body, timeout: (sent.append(json.loads(body)["type"]) or (201, ""))):
            sync.push()
        self.assertEqual(sent, ["declaration", "result", "question"])

    def test_pull_takes_a_status_chosen_on_the_site(self):
        q = self.open()

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self, limit):
                return json.dumps({"questions": [
                    {"question_id": q.id, "status": "ko", "status_by_hand": True}]}).encode()

        with mock.patch.dict(os.environ, {"PWB_API_KEY": "k"}), \
                mock.patch.object(sync, "_open", lambda request, timeout: Response()):
            self.assertEqual(qa.pull(), 1)
            self.assertEqual(qa.pull(), 0)
        self.assertEqual(q.data["status"], "ko")
        self.assertEqual(q.data["status_rev"], 0)  # not sent back as a setting of ours

    def test_cli_and_history_group_by_question_open_ones_first(self):
        done = self.open("Closed one")
        done.close("No.")
        run = self.run_logged()
        with mock.patch("sys.stdout") as out, mock.patch("pathlib.Path.cwd", return_value=self.project):
            self.assertEqual(cli.main(["question", "open", "Open one"]), 0)
        new = registry.questions()[-1]["question_id"]
        self.assertEqual(cli.main(["question", "ask", new, "A?", "--run", run.id]), 0)
        self.assertEqual(cli.main(["question", "ask", new, "Later?"]), 0)
        with mock.patch("builtins.print") as printed:
            self.assertEqual(cli.main(["history"]), 0)
        text = "\n".join(str(c.args[0]) for c in printed.call_args_list)
        self.assertLess(text.index("Open one"), text.index("Closed one"))
        self.assertIn("not tested yet", text)
        self.assertNotIn("runs without a question", text.split("1. A?")[0])




if __name__ == "__main__":
    unittest.main()
