"""Small synthetic custody-format regressions; no provider/model access."""
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import archive_results as custody


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.work = self.root / "worker"
        self.work.mkdir()
        self.driver = self.root / "run.py"
        self.driver.write_bytes(b"# inert synthetic driver\n")
        self.source_raw = b"# inert synthetic source\n"
        sources = {"schema": "cog021-source-v1", "files": {"train.py": custody.sha256(self.source_raw)}}
        self.build = {"kernel_ref": "example/cog021-fixture", "source_manifest": sources,
                      "source_manifest_sha256": custody.sha256(custody.canonical_json(sources)),
                      "payload_sha256": "a" * 64, "run_sha256": custody.sha256(self.driver.read_bytes())}
        reconciliation = {"canonical_ref": self.build["kernel_ref"], "version": 1, "kernel_id": 123,
                          "run_sha256": self.build["run_sha256"], "exact_provider_source_verified": True}
        self.build_path = self.root / "BUILD_RECEIPT.json"
        self.build_path.write_bytes(custody.canonical_json(self.build))
        self.reconciliation = self.root / "RECONCILED_LAUNCH.json"
        self.reconciliation.write_bytes(custody.canonical_json(reconciliation))
        self.members = {
            "source/train.py": self.source_raw,
            "evidence/execution.json": custody.canonical_json({"status": "failed", "training_started": True, "job": self.build}),
            "evidence/shard_0/process.log": b"synthetic negative outcome\n",
            "evidence/shard_0/example/interrupted.pt": b"synthetic checkpoint bytes\0\xff",
        }
        self.write_worker()

    def tearDown(self):
        self.temp.cleanup()

    def write_worker(self):
        for name, raw in self.members.items():
            path = self.work / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        hashes = {name: custody.sha256(raw) for name, raw in self.members.items()}
        (self.work / custody.ENVELOPE_NAME).write_bytes(custody.canonical_json(hashes))

    def build_archive(self, name="archive"):
        return custody.archive_results(self.work, self.root / name, self.build_path,
                                       self.reconciliation, self.driver)

    def test_reproducible_partial_archive_and_part_roundtrip(self):
        # Cross the actual 1 MiB boundary; these are fabricated format bytes.
        self.members["evidence/shard_0/example/interrupted.pt"] = b"z" * (custody.PART_BYTES + 11)
        self.write_worker()
        first, second = self.build_archive("first"), self.build_archive("second")
        self.assertEqual(first, second)
        self.assertEqual(first["identity"]["worker_status"], "failed")
        self.assertFalse(first["remote_custody_verified"])
        self.assertEqual(first["scientific_acceptance"], "NOT_DETERMINED_BY_ARCHIVER")
        self.assertEqual(len(first["parts"]), 2)
        joined = b"".join((self.root / "first" / part["name"]).read_bytes() for part in first["parts"])
        self.assertEqual(custody.sha256(joined), first["archive"]["sha256"])
        with zipfile.ZipFile(self.root / "first" / custody.ARCHIVE_NAME) as archive:
            for name, raw in self.members.items():
                self.assertEqual(archive.read(custody.WORKER_PREFIX + "/" + name), raw)
        with self.assertRaises(FileExistsError):
            self.build_archive("first")

    def test_corruption_missing_and_extra_members_fail_before_output(self):
        path = self.work / "source/train.py"
        for mutation in ("changed", "missing", "extra"):
            with self.subTest(mutation=mutation):
                self.write_worker()
                if mutation == "changed":
                    path.write_bytes(b"wrong bytes")
                elif mutation == "missing":
                    path.unlink()
                else:
                    (self.work / "unlisted.txt").write_text("unexpected")
                with self.assertRaises(custody.CustodyError):
                    self.build_archive()
                self.assertFalse((self.root / "archive").exists())

    def test_unsafe_path_duplicate_key_and_symlink_fail(self):
        envelope = self.work / custody.ENVELOPE_NAME
        envelope.write_text(json.dumps({"../outside": "a" * 64}))
        with self.assertRaises(custody.CustodyError):
            self.build_archive()
        envelope.write_text('{"source/train.py":"' + "a" * 64 + '","source/train.py":"' + "a" * 64 + '"}')
        with self.assertRaises(custody.CustodyError):
            self.build_archive()
        self.write_worker()
        (self.work / "source/link.py").symlink_to(self.driver)
        with self.assertRaises(custody.CustodyError):
            self.build_archive()

    def test_identity_mismatch_and_in_tree_output_fail(self):
        original = self.reconciliation.read_bytes()
        receipt = json.loads(original)
        receipt["version"] = 2
        self.reconciliation.write_bytes(custody.canonical_json(receipt))
        with self.assertRaises(custody.CustodyError):
            self.build_archive()
        self.reconciliation.write_bytes(original)
        self.driver.write_bytes(b"different provider source")
        with self.assertRaises(custody.CustodyError):
            self.build_archive()
        self.assertFalse((self.root / "archive").exists())
        with self.assertRaises(custody.CustodyError):
            custody.archive_results(self.work, self.work / "archive", self.build_path,
                                    self.reconciliation, self.driver)


if __name__ == "__main__":
    unittest.main()
