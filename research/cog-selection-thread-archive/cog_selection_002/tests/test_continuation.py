"""Risk-focused tests for offline decisions and complete accounting boundaries."""
import copy
import math
from pathlib import Path
import tempfile
import unittest

from cogselect import accounting as acc
from cogselect.continuation import ARMS, POLICIES, make_schedules, run_continuation
from cogselect.evidence import load_walsh, validate_walsh, verify_sources, SOURCE
from cogselect.policies import (PrefixPoint, checked_prefix, diverse_select, extrapolate,
                               prefix_select, protected_select, rank_scores)


class ContinuationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, _ = load_walsh()
        cls.rows = {r['arm']: r for r in cls.data['results'] if r['seed'] == 17}
        cls.result = run_continuation(cls.data)

    def test_pinned_scientific_contract(self):
        self.assertEqual(len(validate_walsh(self.data)), 15)
        self.assertTrue(all(r['verified'] for r in verify_sources()))

    def test_changed_receipt_rejected_before_parse(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'receipt.json'
            p.write_bytes((SOURCE / 'sources/walsh002/gpu_equal_time.json').read_bytes() + b' ')
            with self.assertRaisesRegex(ValueError, 'digest'):
                load_walsh(p)

    def test_protected_test_flags_rejected(self):
        for location in ('row', 'panel'):
            d = copy.deepcopy(self.data)
            if location == 'row':
                d['results'][0]['test_accessed'] = True
            else:
                d['execution_identity']['data']['test_accessed'] = True
            with self.subTest(location=location), self.assertRaises(ValueError):
                validate_walsh(d)

    def test_identity_drift_rejected(self):
        d = copy.deepcopy(self.data)
        d['results'][0]['identity_sha256'] = '0' * 64
        with self.assertRaises(ValueError):
            validate_walsh(d)

    def test_underbudget_and_partial_validation_rejected(self):
        for field, value in [('training_seconds', 14.0), ('targets', 1)]:
            d = copy.deepcopy(self.data)
            o = d['results'][0]['observations'][0]
            if field == 'targets':
                o['validation']['targets'] = value
            else:
                o[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_walsh(d)

    def test_all_prefix_policies_retain_pilot_winner(self):
        for row in self.result['summaries']:
            if not row['policy'].startswith('random'):
                self.assertEqual(row['mean_language_regret_bpb'], 0)
                self.assertEqual(row['probability_retaining_endpoint_winner'], 1)
            self.assertIsNone(row['realized_savings'])
            self.assertIsNone(row['competent_memory_selection'])

    def test_exact_random_expected_outcome(self):
        summary = {r['policy']: r for r in self.result['summaries']}
        for policy in ('random_prerun_2', 'random_prefix15_2'):
            self.assertAlmostEqual(summary[policy]['mean_language_regret_bpb'], 0.7050590686327125, places=12)
            self.assertAlmostEqual(summary[policy]['probability_retaining_endpoint_winner'], .4, places=12)

    def test_costs_reflect_all_prefixes_and_cumulative_continuation(self):
        expected = {'all_full': 300, 'random_prerun_2': 120, 'random_prefix15_2': 165,
                    'prefix15_1': 120, 'prefix15_2': 165, 'prefix30_2': 210,
                    'successive_halving_5_3_2': 180, 'aggressive_halving_5_2_1': 135,
                    'extrapolate_log_30_2': 210, 'diverse15_2': 165, 'diverse15_3': 210}
        for r in self.result['summaries']:
            if r['policy'] in expected:
                self.assertAlmostEqual(r['mean_resources']['nominal_training_seconds'], expected[r['policy']])
            self.assertGreater(r['mean_resources']['step_boundary_overshoot_seconds_included'], 0)

    def test_two_candidate_result_matches_original(self):
        r = next(r for r in self.result['summaries'] if r['policy'] == 'prefix15_2')
        self.assertAlmostEqual(r['nominal_training_fraction_reduction'], .45)
        self.assertAlmostEqual(r['mean_resources']['recorded_prefix_training_seconds_sum'], 165.40452072766934)

    def test_halving_stage_sizes(self):
        r = make_schedules(self.rows, 'successive_halving_5_3_2')[0]
        self.assertEqual([len(s['survivors']) for s in r['stages']], [3, 2])
        self.assertEqual(sorted(r['last_budget'].values()), [15, 15, 30, 60, 60])

    def test_full_cost_not_double_counted(self):
        r = acc.replay_cost(self.rows, dict.fromkeys(ARMS, 60.0))
        total = sum(x['end_to_end_seconds'] for x in self.rows.values())
        self.assertAlmostEqual(r['local_analogue_seconds_interval'][0], total)
        self.assertAlmostEqual(r['local_analogue_seconds_interval'][1], total)

    def test_invalid_cost_horizon_and_missing_arm(self):
        for budget in (14, -1, float('nan')):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                acc.replay_cost(self.rows, dict.fromkeys(ARMS, budget))
        with self.assertRaises(ValueError):
            acc.replay_cost(self.rows, {'native': 60})

    def test_unknown_future_costs_stay_unknown(self):
        r = acc.replay_cost(self.rows, make_schedules(self.rows, 'prefix15_2')[0]['last_budget'])
        self.assertIsNone(r['cost_usd'])
        self.assertIsNone(r['future_complete_cost_upper_bound'])
        self.assertFalse(r['local_interval_is_bound_on_future_cost'])

    def test_historical_resource_reconciliation(self):
        r = acc.historical_ledger(self.data)
        self.assertEqual(r['reconciliation_error_seconds'], 0)
        self.assertAlmostEqual(r['local_fit_wall_seconds'], 996.5417133259998)
        self.assertAlmostEqual(r['training_loop_seconds'], 901.1407239170157)
        self.assertEqual(r['training_target_presentations'], 486866944)
        self.assertEqual(r['warmup_target_presentations_not_scientific_exposure'], 983040)
        self.assertEqual(r['validation_target_presentations_in_fit'], 68880420)
        self.assertEqual(r['validation_target_presentations_in_replay'], 51660315)
        self.assertEqual(r['bundle_bytes_total'], 204157557)
        for key in ('energy_joules', 'billed_gpu_hours', 'training_flops', 'total_cost_usd'):
            self.assertIsNone(r[key])

    def test_replay_target_counts_use_actual_records(self):
        d = copy.deepcopy(self.data)
        d['replays'] = d['replays'][:1]
        self.assertEqual(acc.historical_ledger(d)['validation_target_presentations_in_replay'], 1148007)

    def test_inconsistent_phase_counts_rejected(self):
        d = copy.deepcopy(self.data)
        d['results'][0]['phase_seconds']['evaluation_seconds'] = 100000
        with self.assertRaises(ValueError):
            acc.historical_ledger(d)


class PolicyBoundaryTests(unittest.TestCase):
    def test_immutable_prefix(self):
        p = PrefixPoint('a', 'm', 15, 15.01, 100, 3.)
        with self.assertRaises(AttributeError):
            p.loss = 0

    def test_future_and_unreached_prefix_rejected(self):
        p = PrefixPoint('a', 'm', 30, 30.01, 200, 2.)
        with self.assertRaises(ValueError):
            checked_prefix({'a': [p]}, 15)
        with self.assertRaises(ValueError):
            PrefixPoint('a', 'm', 30, 15, 100, 2.)

    def test_terminal_and_nonfinite_cutoff_rejected(self):
        h = {'a': [PrefixPoint('a', 'm', 15, 15, 100, 3.)]}
        for cutoff in (60, float('nan'), float('inf'), -1, True):
            with self.subTest(cutoff=cutoff), self.assertRaises(ValueError):
                checked_prefix(h, cutoff)

    def test_extrapolation_abstains_with_one_point(self):
        h = {'a': [PrefixPoint('a', 'm', 15, 15, 100, 3.)]}
        with self.assertRaisesRegex(ValueError, 'abstain'):
            extrapolate(h, 15)

    def test_two_point_log_forecast_and_worsening_curve(self):
        a = (PrefixPoint('a', 'm', 15, 15, 100, 3.), PrefixPoint('a', 'm', 30, 30, 200, 2.))
        b = (PrefixPoint('b', 'm', 15, 15, 100, 1.), PrefixPoint('b', 'm', 30, 30, 200, 2.))
        r = extrapolate({'a': a, 'b': b}, 30)
        self.assertAlmostEqual(r['a'], 1.0)
        self.assertEqual(r['b'], 2.0)

    def test_invalid_k_and_protected_capacity(self):
        h = {a: (PrefixPoint(a, a, 15, 15, 100, 2.),) for a in ('a', 'b')}
        for k in (0, 3, True):
            with self.subTest(k=k), self.assertRaises(ValueError):
                prefix_select(h, 15, k)
        with self.assertRaises(ValueError):
            protected_select(h, 15, 1, ('a', 'b'))
        with self.assertRaises(ValueError):
            protected_select(h, 15, 0, ())

    def test_diversity_and_ties_follow_static_semantics(self):
        h = {a: (PrefixPoint(a, f, 15, 15, 100, loss),) for a, f, loss in
             (('a', 'fast', 1.), ('b', 'fast', 1.1), ('c', 'memory', 1.2))}
        self.assertEqual(prefix_select(h, 15, 2), ['a', 'b'])
        self.assertEqual(diverse_select(h, 15, 2), ['a', 'c'])
        self.assertEqual(rank_scores({'b': 1., 'a': 1.}, 1), ['a'])


class BudgetTests(unittest.TestCase):
    def test_partial_bill_not_complete(self):
        bill = acc.complete_bill(acc.bill_template())
        self.assertIsNone(bill['total'])
        self.assertFalse(bill['complete'])
        self.assertEqual(len(bill['missing_categories']), len(acc.REQUIRED_COST_CATEGORIES))

    def test_complete_declared_bill_requires_receipts(self):
        items = [{'category': c, 'currency': 'USD', 'amount': 1., 'status': 'measured',
                  'receipt': 'fixture://receipt', 'scope': 'synthetic unit test'} for c in acc.REQUIRED_COST_CATEGORIES]
        b = acc.complete_bill(items)
        self.assertEqual(b['total'], len(acc.REQUIRED_COST_CATEGORIES))
        self.assertTrue(b['complete'])
        self.assertFalse(b['receipt_contents_independently_verified'])

    def test_invalid_money_and_duplicates_rejected(self):
        item = {'category': 'selector_fit', 'currency': 'USD', 'amount': 1., 'status': 'scenario', 'assumptions': 'fixture'}
        with self.assertRaises(ValueError):
            acc.complete_bill([item, item])
        for value in (-1, float('inf'), float('nan')):
            with self.subTest(value=value), self.assertRaises(ValueError):
                acc.complete_bill([{**item, 'amount': value}])
        with self.assertRaises(ValueError):
            acc.complete_bill([{**item, 'currency': 'NGN'}])

    def test_sensitivity_denominator_includes_common_overhead(self):
        r = acc.schedule_sensitivity(fractions=(.25,), overheads=(.15,), common_overhead_fraction=.2)[0]
        self.assertAlmostEqual(r['schedule_training_fraction'], .55)
        self.assertAlmostEqual(r['scenario_reduction_fraction'], .25)
        self.assertAlmostEqual(r['scenario_total_fraction'], .75)

    def test_extra_cost_can_erase_nominal_reduction(self):
        r = acc.schedule_sensitivity(fractions=(.75,), overheads=(.30,))[0]
        self.assertLess(r['scenario_reduction_fraction'], 0)

    def test_scaling_proxy_not_measured_COG(self):
        rows = acc.scaling_scenarios()['rows']
        r = next(r for r in rows if r['parameters'] == 2_000_000_000 and r['assumed_subword_tokens_per_parameter'] == 20)
        self.assertEqual(r['dense_transformer_proxy_flops'], 480_000_000_000_000_000_000)
        self.assertEqual(r['ratio_to_100M_at_same_tokens_per_parameter'], 400)
        self.assertIsNone(r['measured_COG_training_dollars'])


if __name__ == '__main__':
    unittest.main()
