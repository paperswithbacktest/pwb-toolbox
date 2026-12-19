"""A free account's showcase key: filtered rows instead of shards (0.2.8).

The API answers ``403 showcase_only`` to a showcase key on the shard routes; the
loader then reads ``/v1/data/{dataset}/rows`` for the rest of the process, passes
the symbols, columns and window it already has, caches the answer by ETag, and
turns a refusal into ``ShowcaseOnlyError`` with the API's own words. The API is
replaced by a fake: nothing touches the network.
"""

import io
import json
import unittest
from unittest import mock

import pandas as pd

import pwb.datasets as ds

KEY = "pwbd_showcase_key"


class _Resp:
    def __init__(self, status=200, body=None, content=b"", headers=None):
        self.status_code = status
        self.ok = status < 400
        self._body = body
        self.content = content
        self.headers = headers or {}

    def json(self):
        if self._body is None:
            raise ValueError("no json")
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise ds.requests.exceptions.HTTPError(f"{self.status_code} Client Error", response=self)


def _parquet(frame):
    buf = io.BytesIO()
    frame.to_parquet(buf)
    return buf.getvalue()


ROWS = pd.DataFrame({
    "symbol": ["SPY", "SPY", "EFA"],
    "date": pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-02"]).date,
    "close": [1.0, 2.0, 3.0],
})
REFUSAL = {"error": "QQQ is not part of the showcase. ... https://paperswithbacktest.com/pricing",
           "code": "showcase_only", "showcase": "the-trend"}


class _FakeApi:
    def __init__(self):
        self.calls = []

    def get(self, url, params=None, headers=None, timeout=None, **_):
        self.calls.append((url, dict(params or {}), dict(headers or {})))
        if "/v1/datasets/" in url:
            return _Resp(403, REFUSAL | {"error": "Whole dataset files are not served to a free showcase key."})
        symbols = (params or {}).get("symbols", "")
        if "QQQ" in symbols:
            return _Resp(403, REFUSAL)
        if (headers or {}).get("If-None-Match") == '"e1"':
            return _Resp(304, headers={"ETag": '"e1"', "X-PWB-Revision": "rev1"})
        return _Resp(200, content=_parquet(ROWS), headers={"ETag": '"e1"', "X-PWB-Revision": "rev1"})


class ShowcaseRowsTest(unittest.TestCase):
    def setUp(self):
        ds._API_ACCESS.clear()
        ds._API_INDEXES.pop("ETFs-Daily-Price", None)
        self.api = _FakeApi()
        self.patches = [
            mock.patch.dict("os.environ", {"PWB_API_KEY": KEY, "HF_ACCESS_TOKEN": ""}),
            mock.patch.object(ds.requests, "get", side_effect=self.api.get),
            mock.patch.object(ds, "_api_file_index", return_value=None),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        ds._API_ACCESS.clear()

    def test_a_refused_shard_listing_switches_to_rows_for_the_process(self):
        frame = ds.load_dataset("ETFs-Daily-Price", ["SPY"], adjust=False, extend=False, to_usd=False)
        self.assertEqual(list(frame["symbol"]), ["SPY", "SPY"])
        urls = [c[0] for c in self.api.calls]
        self.assertTrue(urls[0].endswith("/v1/datasets/ETFs-Daily-Price"))
        self.assertTrue(urls[1].endswith("/v1/data/ETFs-Daily-Price/rows"))
        self.assertEqual(self.api.calls[1][1]["symbols"], "SPY")
        # The key travels in the header, never in the query.
        self.assertEqual(self.api.calls[1][2]["pwb-api-key"], KEY)
        self.assertNotIn(KEY, json.dumps(self.api.calls[1][1]))
        # Next load: straight to rows, revalidated by ETag.
        ds.load_dataset("ETFs-Daily-Price", ["SPY"], adjust=False, extend=False, to_usd=False)
        self.assertTrue(self.api.calls[2][0].endswith("/rows"))
        self.assertEqual(self.api.calls[2][2].get("If-None-Match"), '"e1"')
        self.assertEqual(ds._API_INDEXES["ETFs-Daily-Price"][0], "rev1")

    def test_a_symbol_outside_the_showcase_raises_a_readable_error(self):
        with self.assertRaises(ds.ShowcaseOnlyError) as ctx:
            ds.load_dataset("ETFs-Daily-Price", ["SPY", "QQQ"], adjust=False, extend=False, to_usd=False)
        self.assertIn("QQQ is not part of the showcase", str(ctx.exception))
        self.assertIn("pricing", str(ctx.exception))
        self.assertNotIn(KEY, str(ctx.exception))

    def test_the_window_is_passed_as_the_api_parses_it_back(self):
        ds._API_ACCESS[ds._key_id(KEY)] = "showcase"
        ds.load_dataset("ETFs-Daily-Price", ["SPY"], start="2020-01-02", end="2020-01-03",
                        columns=["close"], adjust=False, extend=False, to_usd=False)
        params = self.api.calls[-1][1]
        self.assertEqual((params["start"], params["end"]), ("2020-01-02", "2020-01-03"))
        self.assertNotIn("shards", params)
        window = ds._Window("2020-01-02 09:30", "2020-01-03")
        self.assertEqual(ds._window_bounds(window), ("2020-01-02T09:30:00", "2020-01-03"))
        shard_window = ds._Window("2020-01-01", None, rows=False)
        self.assertEqual(ds._window_bounds(shard_window), ("2020-01-01", None))

    def test_the_api_origin_can_be_pointed_elsewhere(self):
        with mock.patch.dict("os.environ", {"PWB_API_URL": "http://127.0.0.1:8810/"}):
            ds._API_ACCESS[ds._key_id(KEY)] = "showcase"
            ds.load_dataset("ETFs-Daily-Price", ["SPY"], adjust=False, extend=False, to_usd=False)
        self.assertEqual(self.api.calls[-1][0], "http://127.0.0.1:8810/v1/data/ETFs-Daily-Price/rows")


class SubscriberKeysAreUnchangedTest(unittest.TestCase):
    def test_a_403_that_is_not_showcase_only_stays_an_http_error(self):
        resp = _Resp(403, {"error": "Invalid PWB-API-Key"})
        self.assertIsNone(ds._showcase_error(resp))
        self.assertIsNone(ds._showcase_error(_Resp(403, None)))
        self.assertIsInstance(ds._showcase_error(_Resp(403, REFUSAL)), ds.ShowcaseOnlyError)


if __name__ == "__main__":
    unittest.main()
