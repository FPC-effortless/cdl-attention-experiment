import unittest
from promote_candidate import validate_review,REVIEW_STATUS,EVIDENCE_FIELDS

class AdmissionTests(unittest.TestCase):
    def setUp(self):
        self.expected={"candidate_recipe_sha256":"a"*64,"candidate_pack_manifest_sha256":"b"*64,"candidate_inventory_sha256":"c"*64,"withheld_inventory_sha256":"d"*64,"panel_files":{"panel.bin":"e"*64}}
        self.review=dict(self.expected,status=REVIEW_STATUS,scope="48_CALIBRATION_FITS_PRIVATE_RESEARCH_ONLY",codeparrot_substitution_approved=True,reviewer="ENGINEERING_FIXTURE_ONLY")
        self.review.update({k:"ENGINEERING_FIXTURE_ONLY" for k in EVIDENCE_FIELDS})
    def test_pending_rejected(self):
        for key,val in [("status","PENDING"),("codeparrot_substitution_approved",False),("rights_evidence","PENDING"),("candidate_inventory_sha256","f"*64),("panel_files",{}),("reviewer","NOT_INDEPENDENTLY_REVIEWED")]:
            with self.subTest(key=key):
                with self.assertRaises(ValueError):validate_review(dict(self.review,**{key:val}),self.expected)
    def test_bound_fixture_shape(self):
        self.assertTrue(validate_review(self.review,self.expected))
        # This only verifies parser behavior, not reviewer identity or admission.
if __name__=="__main__":unittest.main(verbosity=2)
