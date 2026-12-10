"""Adversarial contract tests; no neural models or training are executed."""
import copy
from datetime import datetime, timedelta
import json
from pathlib import Path
import tempfile
import unittest

from fixtures import fixture_plan, fixture_endpoints, FIXTURE_RIDGE_ORDER
from shadow import validate_plan, lock_decisions, adjudicate, digest


class ShadowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.plan = fixture_plan()

    def seal(self, plan=None, order=None, name='sealed'):
        plan = plan or self.plan
        receipt = lock_decisions(plan, order or FIXTURE_RIDGE_ORDER, self.base / name)
        return receipt, self.base / name / 'decision.json'

    def test_valid_plan_and_every_endpoint_inventory(self):
        validate_plan(self.plan)
        receipt, path = self.seal()
        d = json.loads(path.read_text())
        self.assertEqual(len(d['required_endpoint_inventory']), 9)
        self.assertEqual(d['policies']['ridge']['selected'], FIXTURE_RIDGE_ORDER[:2])
        self.assertEqual(len(d['policies']['random']['selected']), 2)
        self.assertFalse(receipt['external_timestamp_attested'])

    def test_no_early_stopping_or_budget_discount_can_be_enabled(self):
        for key in ('early_stop_enabled', 'cancel_candidate_enabled', 'reduce_training_allocation_enabled',
                    'automatic_live_pruning_enable'):
            p = copy.deepcopy(self.plan); p[key] = True
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_plan(p)
        p = copy.deepcopy(self.plan); p['budget_credit_fraction'] = .45
        with self.assertRaises(ValueError): validate_plan(p)

    def test_started_or_unbound_campaign_rejected(self):
        p = copy.deepcopy(self.plan); p['training_started'] = True
        with self.assertRaises(ValueError): validate_plan(p)
        p = copy.deepcopy(self.plan); p['campaign_id'] = None
        with self.assertRaises(ValueError): validate_plan(p)
        p = copy.deepcopy(self.plan); p['provenance']['coefficient_sha256'] = None
        with self.assertRaises(ValueError): validate_plan(p)

    def test_gate_manifest_is_content_bound(self):
        p = copy.deepcopy(self.plan); p['gates'][0]['threshold'] = 999
        with self.assertRaises(ValueError): validate_plan(p)

    def test_both_language_and_memory_gates_required(self):
        for kind in ('language', 'memory'):
            p = copy.deepcopy(self.plan); p['gates'] = [g for g in p['gates'] if g['kind'] == kind]
            p['provenance']['gate_manifest_sha256'] = digest(p['gates'])
            with self.subTest(kind=kind), self.assertRaises(ValueError): validate_plan(p)

    def test_protected_plan_and_endpoint_rejected(self):
        p = copy.deepcopy(self.plan); p['protected_test_accessed'] = True
        with self.assertRaises(ValueError): validate_plan(p)
        receipt, path = self.seal()
        for key, value in [('role', 'TEST'), ('protected', True)]:
            rows = fixture_endpoints(self.plan, receipt); rows[0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                adjudicate(self.plan, path, receipt, rows)

    def test_rank_must_cover_exact_cohort_once(self):
        for order in (["fast_language"], ["fast_language", "fast_language", "joint_candidate"],
                      ["fast_language", "weak_memory", "unknown"]):
            with self.subTest(order=order), self.assertRaises(ValueError):
                self.seal(order=order)

    def test_existing_decision_cannot_be_overwritten(self):
        _, path = self.seal(); old = path.read_bytes()
        with self.assertRaises((FileExistsError, ValueError)):
            self.seal(order=list(reversed(FIXTURE_RIDGE_ORDER)))
        self.assertEqual(path.read_bytes(), old)

    def test_random_control_reproducible_and_without_replacement(self):
        _, a = self.seal(name='a'); _, b = self.seal(name='b')
        x = json.loads(a.read_text())['policies']['random']['selected']
        y = json.loads(b.read_text())['policies']['random']['selected']
        self.assertEqual(x, y); self.assertEqual(len(x), len(set(x)))

    def test_committed_payload_mutation_rejected(self):
        receipt, path = self.seal(); rows = fixture_endpoints(self.plan, receipt)
        data = json.loads(path.read_text()); data['policies']['ridge']['selected'] = ['joint_candidate', 'fast_language']
        path.write_text(json.dumps(data))
        with self.assertRaises(ValueError): adjudicate(self.plan, path, receipt, rows)

    def test_changed_plan_rejected_after_lock(self):
        receipt, path = self.seal(); rows = fixture_endpoints(self.plan, receipt)
        p = copy.deepcopy(self.plan); p['random_seed'] += 1
        with self.assertRaises(ValueError): adjudicate(p, path, receipt, rows)

    def test_joint_candidate_miss_detected(self):
        receipt, path = self.seal(); rows = fixture_endpoints(self.plan, receipt)
        r = adjudicate(self.plan, path, receipt, rows)
        self.assertEqual(r['status'], 'complete')
        self.assertEqual(r['joint_qualified_config_ids'], ['joint_candidate'])
        self.assertEqual(r['policies']['ridge']['excluded_qualified_config_ids'], ['joint_candidate'])
        self.assertTrue(r['policies']['ridge']['excludes_any_qualified'])
        self.assertTrue(r['policies']['ridge']['lost_all_qualified'])
        self.assertEqual(r['policies']['ridge']['qualified_miss_rate'], 1)

    def test_retaining_one_qualified_does_not_hide_excluding_another(self):
        receipt, path = self.seal(); rows = fixture_endpoints(self.plan, receipt)
        for row in rows:
            if row['config_id'] == 'fast_language':
                for metric in ('four_paired', 'eight_paired', 'revision'): row['metrics'][metric] = .95
        r = adjudicate(self.plan, path, receipt, rows)['policies']['ridge']
        self.assertTrue(r['excludes_any_qualified']); self.assertFalse(r['lost_all_qualified'])
        self.assertEqual(r['qualified_miss_rate'], .5)

    def test_all_seeds_must_meet_every_gate(self):
        receipt, path = self.seal(); rows = fixture_endpoints(self.plan, receipt)
        next(row for row in rows if row['config_id'] == 'joint_candidate')['metrics']['revision'] = .89
        r = adjudicate(self.plan, path, receipt, rows)
        self.assertEqual(r['joint_qualified_count'], 0)

    def test_no_qualified_candidate_is_uninformative(self):
        receipt, path = self.seal(); rows = fixture_endpoints(self.plan, receipt, memory_competence=False)
        r = adjudicate(self.plan, path, receipt, rows)
        self.assertEqual(r['status'], 'uninformative_for_competent_model_elimination')
        for pol in r['policies'].values():
            self.assertIsNone(pol['qualified_miss_rate']); self.assertIsNone(pol['excludes_any_qualified'])

    def test_missing_failed_or_underbudget_endpoint_is_incomplete(self):
        receipt, path = self.seal()
        for mode in ('missing', 'failed', 'training_targets', 'memory_examples'):
            rows = fixture_endpoints(self.plan, receipt)
            if mode == 'missing': rows.pop()
            elif mode == 'failed': rows[0]['status'] = 'failed'; rows[0].pop('metrics')
            else: rows[0][mode] -= 1
            with self.subTest(mode=mode):
                r = adjudicate(self.plan, path, receipt, rows)
                self.assertEqual(r['status'], 'incomplete')
                self.assertIsNone(r['joint_qualified_count'])
                self.assertIsNone(r['policies']['ridge']['qualified_miss_rate'])

    def test_duplicate_or_unknown_endpoint_rejected(self):
        receipt, path = self.seal()
        rows = fixture_endpoints(self.plan, receipt); rows.append(copy.deepcopy(rows[0]))
        with self.assertRaises(ValueError): adjudicate(self.plan, path, receipt, rows)
        rows = fixture_endpoints(self.plan, receipt); rows[0]['config_id'] = 'not_in_campaign'
        with self.assertRaises(ValueError): adjudicate(self.plan, path, receipt, rows)

    def test_source_or_recipe_drift_rejected(self):
        receipt, path = self.seal()
        for key in ('source_sha256', 'recipe_sha256'):
            rows = fixture_endpoints(self.plan, receipt); rows[0][key] = '0' * 64
            with self.subTest(key=key), self.assertRaises(ValueError):
                adjudicate(self.plan, path, receipt, rows)

    def test_data_inventory_drift_or_missing_identity_rejected(self):
        receipt, path = self.seal()
        for mode in ('changed', 'missing'):
            rows = fixture_endpoints(self.plan, receipt)
            if mode == 'changed': rows[0]['data_manifest_sha256'] = '0' * 64
            else: del rows[0]['data_manifest_sha256']
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                adjudicate(self.plan, path, receipt, rows)

    def test_plan_rejects_accidental_endpoint_labels(self):
        p = copy.deepcopy(self.plan); p['terminal_memory_scores'] = {'joint_candidate': 1.0}
        with self.assertRaises(ValueError): validate_plan(p)

    def test_nontrivial_elimination_opportunity_required(self):
        p = copy.deepcopy(self.plan); p['candidates'] = p['candidates'][:2]
        with self.assertRaises(ValueError): validate_plan(p)

    def test_negative_bits_per_byte_rejected(self):
        p = copy.deepcopy(self.plan); p['gates'][0]['threshold'] = -1
        p['provenance']['gate_manifest_sha256'] = digest(p['gates'])
        with self.assertRaises(ValueError): validate_plan(p)
        receipt, path = self.seal(); rows = fixture_endpoints(self.plan, receipt)
        rows[0]['metrics']['language_bpb'] = -1
        with self.assertRaises(ValueError): adjudicate(self.plan, path, receipt, rows)

    def test_precommit_or_reversed_timestamps_rejected(self):
        receipt, path = self.seal()
        for mode in ('started_before_commit', 'recorded_before_start', 'naive_time'):
            rows = fixture_endpoints(self.plan, receipt)
            if mode == 'started_before_commit': rows[0]['training_started_at_utc'] = '2000-01-01T00:00:00+00:00'
            elif mode == 'recorded_before_start': rows[0]['recorded_at_utc'] = '2000-01-01T00:00:00+00:00'
            else: rows[0]['recorded_at_utc'] = '2030-01-01T00:00:00'
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                adjudicate(self.plan, path, receipt, rows)

    def test_nonfinite_or_missing_metrics_rejected(self):
        receipt, path = self.seal()
        for value in (float('nan'), float('inf'), True):
            rows = fixture_endpoints(self.plan, receipt); rows[0]['metrics']['language_bpb'] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                adjudicate(self.plan, path, receipt, rows)
        rows = fixture_endpoints(self.plan, receipt); del rows[0]['metrics']['revision']
        with self.assertRaises(ValueError): adjudicate(self.plan, path, receipt, rows)

    def test_final_metrics_never_modify_sealed_choices(self):
        receipt, path = self.seal(); before = path.read_bytes()
        a = fixture_endpoints(self.plan, receipt)
        b = fixture_endpoints(self.plan, receipt, memory_competence=False)
        adjudicate(self.plan, path, receipt, a); adjudicate(self.plan, path, receipt, b)
        self.assertEqual(path.read_bytes(), before)

    def test_success_never_enables_pruning_or_budget_credit(self):
        receipt, path = self.seal(order=['joint_candidate', 'fast_language', 'weak_memory'])
        r = adjudicate(self.plan, path, receipt, fixture_endpoints(self.plan, receipt))
        self.assertFalse(r['policies']['ridge']['excludes_any_qualified'])
        self.assertEqual(r['budget_credit_fraction'], 0)
        self.assertIsNone(r['realized_savings_fraction'])
        self.assertFalse(r['automatic_live_pruning_enable'])


if __name__ == '__main__': unittest.main()
