import tempfile
from pathlib import Path
import unittest

from run import safe_destination
from cogselect.evidence import ROOT, SOURCE


class OutputCustodyTests(unittest.TestCase):
    def test_cannot_write_sources(self):
        with self.assertRaises(ValueError):
            safe_destination(SOURCE / 'new-output')

    def test_cannot_write_parent_or_root(self):
        for p in (ROOT, ROOT.parent):
            with self.subTest(p=p), self.assertRaises(ValueError):
                safe_destination(p)

    def test_cannot_overwrite_outputs(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileExistsError):
                safe_destination(Path(d))

    def test_fresh_output_allowed(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'fresh'
            self.assertEqual(safe_destination(p), p)


if __name__ == '__main__':
    unittest.main()
