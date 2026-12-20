"""A dataset that publishes several generations is read at the current one only."""

import json
import os
import tempfile
import unittest
from unittest import mock

import pandas as pd

import pwb.datasets as ds

NAME = "WorldModel-Identifiers"
SHA = "c" * 40
OLD, NEW = "generations/g1/data", "generations/g2/data"
FILES = [f"{d}/train-{y}.parquet" for d in (OLD, NEW) for y in (2025, 2026)]
MANIFEST = {
    "version": 1,
    "current": "v2",
    "generations": [
        {"vintage": v, "files": {f"{d}/train-{y}.parquet": "0" * 64 for y in (2025, 2026)}}
        for v, d in (("v1", OLD), ("v2", NEW))
    ],
}


class Repository(unittest.TestCase):
    """A two-generation repository on disk, standing for the Hub and the API."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        self.downloaded = []
        for path in FILES:
            self.write(path, path.split("/")[1], int(path[-12:-8]))
        self.manifest(MANIFEST)

    def write(self, path, generation, year):
        target = os.path.join(self.root, path)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        pd.DataFrame({"value": [f"cik{year}"], "vintage": [generation]}).to_parquet(target)

    def manifest(self, content):
        with open(os.path.join(self.root, "manifest.json"), "w") as fh:
            json.dump(content, fh)

    def download(self, repo_id=None, filename=None, **_):
        self.downloaded.append(filename)
        return os.path.join(self.root, filename)

    def hub(self, files, name=NAME, **kwargs):
        with mock.patch.dict(os.environ, {"HF_ACCESS_TOKEN": "hf_x", "PWB_PREPARED_CACHE": "0"}), \
                mock.patch.object(ds, "_hub_snapshot", return_value=(SHA, files + ["manifest.json"])), \
                mock.patch.object(ds, "hf_hub_download", self.download):
            return ds.load_dataset(name, use_hf=True, **kwargs)

    def test_only_the_current_generation_is_read_and_downloaded(self):
        frame = self.hub(FILES)
        self.assertEqual(sorted(frame["value"]), ["cik2025", "cik2026"])
        self.assertEqual(set(frame["vintage"]), {"g2"})
        self.assertFalse([f for f in self.downloaded if f.startswith(OLD)])

    def test_all_generations_keeps_every_vintage(self):
        frame = self.hub(FILES, all_generations=True)
        self.assertEqual(len(frame), 4)
        self.assertEqual(set(frame["vintage"]), {"g1", "g2"})
        self.assertNotIn("manifest.json", self.downloaded)
        # The setting does not outlive its call.
        self.assertEqual(len(self.hub(FILES)), 2)

    def test_a_manifest_without_a_current_generation_is_an_error(self):
        for content in ({"version": 1}, {"current": "v9", "generations": MANIFEST["generations"]}):
            self.manifest(content)
            with self.assertRaisesRegex(ValueError, "all_generations=True"):
                self.hub(FILES)

    def test_a_dataset_without_generations_does_not_ask_for_a_manifest(self):
        self.write("data/train-2025.parquet", "x", 2025)
        os.remove(os.path.join(self.root, "manifest.json"))
        self.assertEqual(len(self.hub(["data/train-2025.parquet"])), 1)

    def test_every_family_of_the_edge_store_at_its_current_generation(self):
        files, families = [], {}
        for family in ("Events", "Technology"):
            spec = families[family] = {"current": "new", "generations": {}}
            for generation in ("old", "new"):
                path = f"family={family}/generation={generation}/train-2026.parquet"
                self.write(path, f"{family}-{generation}", 2026)
                files.append(path)
                spec["generations"][generation] = {
                    "id": generation, "files": {path: "0" * 64}, "parity": {"missing": 0, "extra": 0}}
        self.manifest({"schema_version": 1, "families": families})
        frame = self.hub(files, name="WorldModel-Edges")
        self.assertEqual(sorted(frame["vintage"]), ["Events-new", "Technology-new"])

    def test_the_api_reads_the_manifest_at_the_listed_revision(self):
        key = "SENTINEL-key"
        urls = [f"https://api/v1/datasets/{NAME}/{p}?revision={SHA}&pwb_api_key={key}" for p in FILES]
        fetched = []

        def get(url):
            fetched.append(url)
            path = ds._api_file_path(url, NAME)[0]
            with open(os.path.join(self.root, path), "rb") as fh:
                return fh.read()

        env = {"PWB_API_KEY": key, "PWB_API_CACHE": "0", "PWB_PREPARED_CACHE": "0",
               "PWB_API_HUB_INDEX": "0"}
        with mock.patch.dict(os.environ, env), \
                mock.patch.dict(ds._API_INDEXES, {}, clear=True), \
                mock.patch.dict(ds._API_ACCESS, {}, clear=True), \
                mock.patch.object(ds, "_api_listing", return_value=urls), \
                mock.patch.object(ds, "_http_get", get):
            frame = ds.load_dataset(NAME)
            self.assertEqual(set(frame["vintage"]), {"g2"})
            self.assertEqual(
                fetched[0], f"https://api/v1/datasets/{NAME}/manifest.json?revision={SHA}&pwb_api_key={key}")
            self.assertEqual(len(fetched), 3)
            self.assertEqual(len(ds.load_dataset(NAME, all_generations=True)), 4)


if __name__ == "__main__":
    unittest.main()
