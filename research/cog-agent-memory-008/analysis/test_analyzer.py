"""Pure statistics/schema checks; no future episodes, model construction or fit."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from analyze_results import audit,audit_cell,exact_mcnemar,pair

ROOT=Path(__file__).resolve().parents[2]

class Checks(unittest.TestCase):
    def test_exact_statistics_examples(self):
        for b,c,p in ((0,0,1),(3,3,1),(8,2,.109375),(10,0,.001953125),(6,0,.03125),(5,0,.0625)):
            original=[0]*b+[1]*c+[0]
            balanced=[1]*b+[0]*c+[0]
            result=exact_mcnemar(original,balanced)
            self.assertEqual(result['two_sided_exact_mcnemar_p'],p)
            self.assertEqual(result['improved'],b);self.assertEqual(result['regressed'],c)
            self.assertEqual(result['two_sided_exact_mcnemar_p'],exact_mcnemar(balanced,original)['two_sided_exact_mcnemar_p'])

    def old_cell(self):
        path=ROOT/'cog_agent_memory_006/remote_output/cog-agent-memory-006/evaluation/cog_none_delay0.json'
        return json.loads(path.read_text())

    def test_existing006_schema(self):
        cell=self.old_cell()
        audit_cell(cell,[row['spec'] for row in cell['rows']],'cog','existing006')
        same=pair(cell['rows'],cell['rows'])
        self.assertEqual(same['task_success']['two_sided_exact_mcnemar_p'],1)
        self.assertEqual(same['error_counts']['scope_errors']['mean_balanced_minus_original'],0)

    def test_tampered_metrics_rejected(self):
        cell=self.old_cell();specs=[row['spec'] for row in cell['rows']]
        cell['rows'][0]['metrics']['task_success']=1
        with self.assertRaises(ValueError):audit_cell(cell,specs,'cog','tampered')

    def test_duplicate_rows_rejected(self):
        cell=self.old_cell();specs=[row['spec'] for row in cell['rows']]
        cell['rows'][-1]=copy.deepcopy(cell['rows'][0])
        with self.assertRaises(ValueError):audit_cell(cell,specs,'cog','duplicate')

    def test_missing_results_never_compare(self):
        with tempfile.TemporaryDirectory() as temp:
            result=audit(Path(temp),ROOT/'cog_agent_memory_006/remote_output/cog-agent-memory-006',ROOT/'cog_agent_memory_008')
            self.assertEqual(result['status'],'incomplete')
            self.assertFalse(result['paired_comparison_performed'])

if __name__=='__main__':unittest.main(verbosity=2)
