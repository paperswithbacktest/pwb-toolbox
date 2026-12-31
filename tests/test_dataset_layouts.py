"""Every layout of the published repositories is read, and what was read before is unchanged."""

import os
from unittest import mock
from urllib.parse import parse_qs, urlparse
import warnings

import pandas as pd
import pytest

import pwb.datasets as ds
from pwb.datasets import layout

SHA = "a" * 40
STAMP = "20261207T203650Z-09809306fabdb777"


class Repository:
    """A repository on disk, standing for the Hub and for the API."""

    def __init__(self, root):
        self.root = root
        self.files = []
        self.downloaded = []

    def write(self, path, **columns):
        target = os.path.join(self.root, path)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        pd.DataFrame({"file": [path], **columns}).to_parquet(target)
        self.files.append(path)

    def hf_hub_download(self, repo_id=None, filename=None, **_):
        self.downloaded.append(filename)
        return os.path.join(self.root, filename)

    def load(self, name="Test-Daily-Table", **kwargs):
        with mock.patch.dict(os.environ, {"HF_ACCESS_TOKEN": "hf_x", "PWB_PREPARED_CACHE": "0"}), \
                mock.patch.object(ds, "_hub_snapshot", return_value=(SHA, sorted(self.files))), \
                mock.patch.object(ds, "hf_hub_download", self.hf_hub_download):
            return ds.load_dataset(name, use_hf=True, **kwargs)

    def load_api(self, listed, name="Test-Daily-Table", index=True, **kwargs):
        """Through the API, whose list is ``listed`` (paths, or converted names)."""
        def url(path):
            query = f"?revision={SHA}&pwb_api_key=k" if not path.startswith("parquet/") else "?pwb_api_key=k"
            return f"https://api/v1/datasets/{name}/{path}{query}"

        def get(address):
            assert parse_qs(urlparse(address).query)["pwb_api_key"] == ["k"]
            path = ds._api_file_path(address, name)[0]
            self.downloaded.append(path)
            with open(os.path.join(self.root, path), "rb") as fh:
                return fh.read()

        env = {"PWB_API_KEY": "k", "PWB_API_CACHE": "0", "PWB_PREPARED_CACHE": "0"}
        found = (SHA, {f: (1, "0" * 64) for f in self.files}) if index else None
        with mock.patch.dict(os.environ, env), \
                mock.patch.dict(ds._API_ACCESS, {}, clear=True), \
                mock.patch.object(ds, "_hub_token", return_value=None), \
                mock.patch.object(ds, "_api_cache_root", return_value=self.root), \
                mock.patch.object(ds, "_api_file_index", return_value=found), \
                mock.patch.object(ds, "_api_listing", return_value=[url(p) for p in listed]), \
                mock.patch.object(ds, "_api_fetch_all",
                                  lambda n, urls, i, r: [ds.BytesIO(get(u)) for u in urls]):
            return ds.load_dataset(name, **kwargs)


@pytest.fixture
def repo(tmp_path):
    return Repository(str(tmp_path))


def _quiet(call, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return call(*args, **kwargs)


# --- which files ------------------------------------------------------------ #
@pytest.mark.parametrize("paths, expected", [
    (["data/train-2024-01.parquet", "data/train-2024-02.parquet"], {"train": 2}),
    (["data/daily.parquet", "data/contracts.parquet", "data/continuous.parquet"],
     {"continuous": 1, "contracts": 1, "daily": 1}),
    (["data/holdings/2024q1_nport.parquet", "data/holdings/2024q2_nport.parquet", "data/funds/2024q1_nport.parquet"],
     {"funds": 1, "holdings": 2}),
    (["events/2015/2015-02-19.parquet", "themes/2015/2015-02-19.parquet"], {"events": 1, "themes": 1}),
    ([f"data/legacy/combined/{STAMP}.parquet", f"data/legacy/futures_only/{STAMP}.parquet"],
     {"legacy/combined": 1, "legacy/futures_only": 1}),
    (["data/backfill.parquet", f"data/{STAMP}.parquet"], {"train": 2}),
    (["releases/2026.10/data/portfolio-returns.parquet"], {"portfolio-returns": 1}),
    (["generations/2026-11-28T18.9Z/edges.parquet", "generations/2026-11-28T18.9Z/entities.parquet"],
     {"edges": 1, "entities": 1}),
    (["data/train-1993.parquet", "price-series/train-1993.parquet"], {"data": 1, "price-series": 1}),
    (["data/contracts-A.parquet", "data/contracts-B.parquet", "data/train-2024-01.parquet"],
     {"contracts": 2, "train": 1}),
    (["family=Events/generation=g1/train-2026.parquet", "family=Technology/generation=g1/train-2026.parquet"],
     {"train": 2}),
])
def test_tables_are_read_off_the_paths(paths, expected):
    assert {name: len(files) for name, files in layout.tables(paths + ["README.md"]).items()} == expected


@pytest.mark.parametrize("paths", [
    ["data/backfill.parquet", f"data/{STAMP}.parquet"],
    ["releases/2026.10/data/portfolio-returns.parquet"],
])
def test_a_single_table_is_read_whatever_its_files_are_called(repo, paths):
    for path in paths:
        repo.write(path)
    assert sorted(_quiet(repo.load)["file"]) == sorted(paths)


def test_the_latest_release_only(repo):
    for release in ("2026.9", "2026.10"):
        repo.write(f"releases/{release}/data/returns.parquet")
    assert list(repo.load()["file"]) == ["releases/2026.10/data/returns.parquet"]
    assert list(repo.load(split="returns")["file"]) == ["releases/2026.10/data/returns.parquet"]
    assert len(repo.load(all_generations=True)) == 2


def test_several_tables_need_a_name(repo):
    paths = ["data/daily.parquet", "data/contracts.parquet"]
    for path in paths:
        repo.write(path)
    with pytest.raises(ds.SeveralTablesError, match="contracts, daily.*split='contracts'"):
        repo.load()
    assert repo.downloaded == []
    assert list(_quiet(repo.load, split="daily")["file"]) == ["data/daily.parquet"]
    with pytest.raises(ValueError, match="No parquet files found for split 'dayly'.*contracts, daily"):
        repo.load(split="dayly")


def test_a_table_at_the_root_of_the_repository_is_found_by_its_directory(repo):
    for path in ("events/2015/2015-02-19.parquet", "themes/2015/2015-02-19.parquet"):
        repo.write(path)
    assert list(repo.load(split="themes")["file"]) == ["themes/2015/2015-02-19.parquet"]


def test_a_window_picks_daily_files_in_year_directories(repo):
    for day in ("2015-02-19", "2015-06-01", "2016-01-04"):
        repo.write(f"themes/{day[:4]}/{day}.parquet", date=[day])
    frame = repo.load(split="themes", start="2015-05-31", end="2015-06-02")
    assert list(frame["file"]) == ["themes/2015/2015-06-01.parquet"]
    assert repo.downloaded == ["themes/2015/2015-06-01.parquet"]
    # The same name outside a year directory says nothing about the rows.
    assert ds._shard_period("data/2015-06-01.parquet") is None


def test_appended_shards_follow_the_numbered_ones(repo):
    base = [f"data/train-0000{i}-of-00002.parquet" for i in range(2)]
    for path in [*base, "data/train-append-0f3.parquet", "provenance/train-append-0f3.parquet"]:
        repo.write(path)
    assert list(_quiet(repo.load)["file"]) == [*base, "data/train-append-0f3.parquet"]
    assert list(repo.load(split="provenance")["file"]) == ["provenance/train-append-0f3.parquet"]


def test_a_former_layout_left_behind_is_still_ignored(repo):
    for path in ("data/train-00000-of-00001.parquet", "data/train-2024-01.parquet"):
        repo.write(path)
    assert list(_quiet(repo.load)["file"]) == ["data/train-2024-01.parquet"]


def test_the_mixed_frame_is_kept_with_a_warning_and_each_table_can_be_read(repo):
    repo.write("data/train-1993.parquet", ticker=["A"])
    repo.write("price-series/train-1993.parquet", series=["A"])
    with pytest.warns(ds.MixedTablesWarning, match="data, price-series"):
        frame = repo.load()
    assert list(frame["file"]) == ["data/train-1993.parquet", "price-series/train-1993.parquet"]
    assert list(frame.columns) == ["file", "ticker", "series"]
    assert list(_quiet(repo.load, split="data").columns) == ["file", "ticker"]
    assert list(_quiet(repo.load, split="price-series").columns) == ["file", "series"]


def test_the_option_quotes_are_refused_and_the_small_tables_load(repo):
    for path in ("data/train-2024-01.parquet", "data/contracts-A.parquet"):
        repo.write(path)
    for split in ("train", "t", "train-2024", "data/train"):
        with pytest.raises(ValueError, match="load_option_chain"):
            repo.load("Options-Daily-Price", split=split)
    assert list(repo.load("Options-Daily-Price", split="contracts")["file"]) == ["data/contracts-A.parquet"]


def test_dataset_tables_lists_the_names(repo):
    files = {f: (1, "0" * 64) for f in ("data/daily.parquet", "data/contracts.parquet")}
    with mock.patch.object(ds, "_api_file_index", return_value=(SHA, files)):
        assert ds.dataset_tables("paperswithbacktest/Futures-Daily-Price") == {"contracts": 1, "daily": 1}


# --- rows without a symbol --------------------------------------------------- #
def test_rows_without_a_symbol_are_left_out_with_a_warning(repo):
    repo.write("data/train-2002.parquet", symbol=pd.Series([None], dtype="string"))
    repo.write("data/train-2010.parquet", symbol=["AAPL"])
    for _ in range(2):  # the second read comes from the memo
        with pytest.warns(ds.MissingSymbolWarning, match="1 of the 2 rows.*keep_missing_symbols=True") as caught:
            frame = repo.load()
        assert list(frame["symbol"]) == ["AAPL"]
        assert [w.filename for w in caught] == [__file__]
    _quiet(repo.load, symbols=["AAPL"])


def test_rows_without_a_symbol_on_request(repo):
    repo.write("data/train-2002.parquet", symbol=pd.Series([None], dtype="string"))
    repo.write("data/train-2010.parquet", symbol=["AAPL"])
    frame = _quiet(repo.load, keep_missing_symbols=True)
    assert frame["symbol"].tolist() == [None, "AAPL"]
    assert frame["symbol"].dtype == object
    assert len(repo.load(symbols=["AAPL"], keep_missing_symbols=True)) == 1
    with pytest.warns(ds.MissingSymbolWarning):  # and the default is not changed by it
        assert len(repo.load()) == 1


def test_a_table_without_any_symbol_is_returned_whole(repo):
    for name in ("x-1", "x-2"):
        repo.write(f"data/train-{name}.parquet", symbol=pd.Series([None], dtype="string"), date=["2024-01-01"])
    assert len(_quiet(repo.load)) == 2
    with pytest.warns(UserWarning, match="carry no period"):
        assert len(repo.load(start="2024-01-01")) == 2
    assert len(_quiet(repo.load, symbols=["AAPL"])) == 0


def test_a_period_without_any_symbol_stays_empty(repo):
    # Only some shards were read: the table may have symbols elsewhere, and has.
    repo.write("data/train-2002.parquet", symbol=pd.Series([None], dtype="string"), date=["2002-05-01"])
    repo.write("data/train-2010.parquet", symbol=["AAPL"], date=["2010-05-01"])
    with pytest.warns(ds.MissingSymbolWarning):
        assert len(repo.load(start="2002-01-01", end="2002-12-31")) == 0


# --- through the API --------------------------------------------------------- #
COT = [f"data/{table}/{STAMP}.parquet" for table in ("legacy/combined", "legacy/futures_only", "tff/combined")]


@pytest.mark.parametrize("index", [True, False])
def test_the_api_reads_the_named_table_only(repo, index):
    for path in COT:
        repo.write(path)
    # The API lists every file when none is named after the split.
    frame = _quiet(repo.load_api, COT, index=index, split="legacy/futures_only")
    assert list(frame["file"]) == [COT[1]]
    assert repo.downloaded == [COT[1]]


def test_the_api_default_split_of_several_tables_is_unchanged(repo):
    for path in COT:
        repo.write(path)
    with pytest.warns(ds.MixedTablesWarning, match="legacy/combined, legacy/futures_only, tff/combined"):
        assert list(repo.load_api(COT)["file"]) == COT


def test_the_api_reads_the_appended_shards(repo):
    base = "data/train-00000-of-00001.parquet"
    extra, provenance = "data/train-append-0f3.parquet", "provenance/train-append-0f3.parquet"
    for path in (base, extra, provenance):
        repo.write(path)
    # The converted index knows the numbered shards only; the repository list, all of them.
    for listed in (["parquet/default/train/0.parquet"], [base, extra, provenance]):
        assert list(repo.load_api(listed)["file"]) == [base, extra]


def test_the_api_list_of_an_ordinary_table_is_not_touched():
    name = "Test-Daily-Table"
    urls = [f"https://api/v1/datasets/{name}/parquet/default/train/{i}.parquet?pwb_api_key=k" for i in range(2)]
    index = (SHA, {f"data/train-0000{i}-of-00002.parquet": (1, "0" * 64) for i in range(2)})
    assert ds._api_select(name, "train", urls, index) is urls
    assert ds._api_select(name, "train", urls, None) is urls


def test_a_generation_path_survives_the_round_trip():
    name, path = "Test-Daily-Table", "generations/20261129T1250+0000/holdings/x-1.parquet"
    listed = [f"https://api/v1/datasets/{name}/parquet/default/train/0.parquet?pwb_api_key=k"]
    built = ds._api_select(name, "holdings", listed, (SHA, {path: (1, "0" * 64), "data/funds/a.parquet": (1, "")}))
    assert [ds._api_file_path(url, name) for url in built] == [(path, SHA)]
