import unittest
from budget import plan

class BudgetTests(unittest.TestCase):
    def audit(self):
        return {'status':'exact_integrity_pass_pending_contamination_audit',
                'tokenization_calibration':{'per_stage_split':[
                    {'stage':'pretrain','split':'train','utf8_bytes':701,'bpe_content_tokens':200},
                    {'stage':'pretrain','split':'test','utf8_bytes':10,'bpe_content_tokens':1}]}}
    def test_reference_units(self):
        r=plan(self.audit(),(10,),(30,))
        c=r['grid'][0]
        self.assertEqual(c['subword_content_targets_reference'],300)
        self.assertEqual(c['utf8_byte_targets_equivalent'],1052)
        self.assertEqual(c['additional_unique_document_token_inventory_needed_for_one_pass'],100)
        self.assertEqual(c['dense_subword_6ND_reference_flops'],18000)
        self.assertEqual(c['existing_corpus_equivalent_passes_if_reused'],1.5)
        self.assertIsNone(c['actual_cog_training_flops'])
    def test_fail_closed_without_calibration(self):
        with self.assertRaises((KeyError,ValueError)): plan({'status':'exact_integrity_pass_pending_contamination_audit'})
    def test_failed_audit_rejected(self):
        a=self.audit(); a['status']='incomplete'
        with self.assertRaises(ValueError): plan(a)
    def test_reject_invalid_grid(self):
        with self.assertRaises(ValueError): plan(self.audit(),(0,),(20,))
    def test_no_negative_inventory_gap(self):
        r=plan(self.audit(),(1,),(20,))
        self.assertEqual(r['grid'][0]['additional_unique_document_token_inventory_needed_for_one_pass'],0)
if __name__=='__main__': unittest.main()
