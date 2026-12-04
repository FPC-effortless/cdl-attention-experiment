"""Pin preflight checks; fail closed on source mutations and missing files."""
import tempfile
import unittest
from pathlib import Path
from verify_source import EXPECTED, assert_pins, git_blob_sha

class SourcePins(unittest.TestCase):
    def test_exact_parent_source_files(self):
        from bridge021 import PARENT
        matches=assert_pins(PARENT)
        self.assertEqual(matches,EXPECTED)

    def test_negative_mismatch_and_missing_source(self):
        with tempfile.TemporaryDirectory() as directory:
            d=Path(directory)
            for name in EXPECTED:
                (d/name).write_text("not the original source")
            with self.assertRaisesRegex(RuntimeError,"source drift"):
                assert_pins(d)
            (d/"data.py").unlink()
            with self.assertRaisesRegex(RuntimeError,"Missing pinned"):
                assert_pins(d)

if __name__=="__main__":unittest.main()
