"""``PWB_API_KEY`` (also the key of ``pwb.registry``) must not break a read the Hub can do."""

import os
import unittest
import warnings
from unittest import mock

import pandas as pd
import requests

import pwb.datasets as ds
from pwb.datasets import options

KEY = "SENTINEL-key-0123456789"
PIN = "a" * 40
NAME = "ETFs-Daily-Price"
FRAME = pd.DataFrame({"symbol": ["SPY"], "date": ["2020-01-02"], "close": [1.0]})


class Fallback(unittest.TestCase):
    def setUp(self):
        ds._API_ACCESS.clear()
        for patcher in (
            mock.patch.dict(os.environ, {"PWB_API_KEY": KEY, "HF_ACCESS_TOKEN": "hf_x",
                                         "PWB_DATASET_REVISIONS": f"{NAME}={PIN}",
                                         "PWB_API_CACHE": "0"}),
            # The converted index of the API: the latest commit, whatever was asked.
            mock.patch.object(ds, "_api_pinned_index", return_value=(PIN, {})),
            mock.patch.object(ds, "_api_listing", return_value=[
                f"https://api/v1/datasets/{NAME}/parquet/default/train/0.parquet?pwb_api_key={KEY}"]),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def load(self):
        return ds._load_dataset_from_pwb(NAME, "train", KEY)

    def test_a_pinned_read_the_api_cannot_serve_comes_from_the_hub(self):
        with mock.patch.object(ds, "_load_dataset_from_hf", return_value=FRAME) as hub, \
                self.assertWarns(UserWarning) as caught:
            self.assertIs(self.load(), FRAME)
        self.assertEqual(hub.call_args[0][:3], (NAME, "train", "hf_x"))
        self.assertNotIn(KEY, str(caught.warning))

    def test_the_cached_login_or_hf_token_stands_in_for_hf_access_token(self):
        os.environ["HF_ACCESS_TOKEN"] = ""
        with mock.patch.object(ds, "get_token", return_value="hf_cached"), \
                mock.patch.object(ds, "_load_dataset_from_hf", return_value=FRAME) as hub, \
                self.assertWarns(UserWarning):
            self.load()
        self.assertEqual(hub.call_args[0][2], "hf_cached")

    def test_without_a_token_the_api_error_stands(self):
        os.environ["HF_ACCESS_TOKEN"] = ""
        with mock.patch.object(ds, "get_token", return_value=None), \
                mock.patch.object(ds, "_load_dataset_from_hf") as hub, \
                self.assertRaises(ds.DatasetRevisionError) as raised:
            self.load()
        hub.assert_not_called()
        self.assertNotIn(KEY, str(raised.exception))

    def test_when_the_hub_fails_too_the_api_error_is_raised(self):
        with mock.patch.object(ds, "_load_dataset_from_hf", side_effect=RuntimeError("no access")), \
                self.assertRaises(ds.DatasetRevisionError):
            self.load()

    def test_an_unpinned_read_never_gets_an_old_local_snapshot(self):
        os.environ["PWB_DATASET_REVISIONS"] = ""
        repo = f"paperswithbacktest/{NAME}"
        down = mock.Mock(**{"return_value.dataset_info.side_effect": ConnectionError("down")})
        refused = requests.exceptions.HTTPError("503")
        old = ("b" * 40, ["data/train-00000-of-00001.parquet"])
        with mock.patch.dict(ds._HUB_SNAPSHOTS, {repo: old}), \
                mock.patch.object(ds, "_HUB_LOCAL_FALLBACK", {repo}), \
                mock.patch.object(ds, "_local_snapshot", return_value=old), \
                mock.patch.object(ds, "HfApi", down), \
                mock.patch.object(ds, "hf_hub_download") as download, \
                mock.patch.object(ds, "_load_from_api", side_effect=refused), \
                warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with self.assertRaisesRegex(RuntimeError, "may be out of date and was not used"):
                self.load()
            # Without the API in play, the local snapshot serves as before.
            self.assertEqual(ds._hub_snapshot(repo, "hf_x"), old)
        download.assert_not_called()
        self.assertEqual(caught, [])

    def test_the_warning_says_when_the_pinned_commit_came_from_the_cache(self):
        key = (f"paperswithbacktest/{NAME}", "pin", PIN)
        with mock.patch.object(ds, "_LOCAL_PINS", {key}), \
                mock.patch.object(ds, "_load_dataset_from_hf", return_value=FRAME), \
                self.assertWarns(UserWarning) as caught:
            self.load()
        self.assertIn("local Hub cache", str(caught.warning))

    def test_shard_sources_and_a_refused_key_fall_back_too(self):
        refused = requests.exceptions.HTTPError("401 Client Error")
        with mock.patch.object(ds, "_pwb_shard_sources", side_effect=refused), \
                mock.patch.object(ds, "_hf_shard_sources", return_value=["local"]), \
                warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.assertEqual(ds.shard_sources(NAME), ["local"])

    def test_option_chain_falls_back(self):
        refused = requests.exceptions.HTTPError("401 Client Error")
        with mock.patch.object(options, "_pwb_sources", side_effect=refused), \
                mock.patch.object(options, "_hf_sources", return_value=[]), \
                mock.patch.object(options, "_read_window", return_value=([], [], "none")), \
                warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = options.load_option_chain("SPY", "2024-01-01", "2024-01-31", verbose=False)
        self.assertTrue(out.empty)
        self.assertIn("could not serve", str(caught[0].message))


class Redaction(unittest.TestCase):
    URL = f"https://api/v1/datasets/x/a.parquet?pwb_api_key={KEY}"

    def test_download_errors_do_not_quote_the_key(self):
        response = requests.Response()
        response.status_code, response.url, response.reason = 403, self.URL, "Forbidden"
        with mock.patch.object(ds.requests, "get", return_value=response), \
                self.assertRaises(requests.exceptions.HTTPError) as raised:
            ds._http_get(self.URL)
        self.assertNotIn(KEY, str(raised.exception))
        session = mock.Mock(**{"get.side_effect": requests.exceptions.ConnectionError(self.URL)})
        with mock.patch.object(options.time, "sleep"), \
                self.assertRaises(requests.exceptions.ConnectionError) as raised:
            options.RangeFile(self.URL, session=session).read(1)
        self.assertNotIn(KEY, str(raised.exception))

    def test_a_malformed_key_is_not_quoted(self):
        with mock.patch.dict(os.environ, {"PWB_API_KEY": KEY + "\n"}):
            self.assertNotIn(KEY, ds._redact_key(f"Invalid header value {KEY + chr(10)!r}"))


if __name__ == "__main__":
    unittest.main()
