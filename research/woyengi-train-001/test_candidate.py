import json,unittest
from pathlib import Path
from acquire_candidate import Dedup,group_key,target_counts
from corpus import read
HERE=Path(__file__).resolve().parent

class CandidateTests(unittest.TestCase):
    def test_exact_and_normalized(self):
        d=Dedup()
        a=b"These are seven words in this example."
        self.assertIsNotNone(d.offer(a)[0]);self.assertEqual(d.offer(a)[1],"raw_duplicate")
        self.assertEqual(d.offer(b" THESE are seven words in this example.  ")[1],"normalized_duplicate")
    def test_group_and_quota(self):
        a=group_key({"url":"https://example.com/a?x=1"},{"repo":"web"},"a")
        b=group_key({"url":"http://example.com/a?x=2"},{"repo":"education"},"b")
        self.assertEqual(a,b)
        self.assertEqual(group_key({"repo_name":"owner/name"},{"code_license_allowlist":[]},"a"),group_key({"repo_name":"owner/name"},{"code_license_allowlist":[]},"b"))
        req,target=target_counts(read(HERE/"recipe.json"),read(HERE/"acquisition_plan.json"))
        self.assertEqual(sum(req.values()),204800);self.assertGreater(sum(target.values()),204800)
if __name__=="__main__":unittest.main(verbosity=2)
