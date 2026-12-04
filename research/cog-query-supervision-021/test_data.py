"""Data contract tests: no neural model or optimization is run."""

from __future__ import annotations

import random
import unittest

import torch

import data


class QuerySemanticsTests(unittest.TestCase):
    def test_oracle_recovers_every_pair_and_layout(self):
        # Independent role parser must handle reversed presentation and key-first
        # syntax, so it cannot simply take the first two key tokens.
        for q0 in range(data.N_KEYS):
            for q1 in range(data.N_KEYS):
                if q0 == q1:
                    continue
                for layout in range(16):
                    query = data.render_query(q0, q1, layout)
                    self.assertEqual(data.parse_query_oracle(query), (q0, q1))

    def test_all_test_atoms_are_trained(self):
        contract = data.data_contract()
        self.assertEqual(contract["unseen_test_token_ids"], [])
        self.assertEqual(set(data.TRAIN_LAYOUT_IDS) & set(data.HELD_LAYOUT_IDS), set())
        for bit in (1, 2, 4, 8):
            self.assertEqual({bool(x & bit) for x in data.TRAIN_LAYOUT_IDS}, {False, True})
            self.assertEqual({bool(x & bit) for x in data.HELD_LAYOUT_IDS}, {False, True})

    def test_holdout_excludes_both_query_directions(self):
        training = set(data.TRAIN_PAIRS)
        for q0, q1 in data.HELD_PAIRS:
            self.assertTrue(data.is_held_pair(q0, q1))
            self.assertNotIn((q0, q1), training)
            self.assertNotIn((q1, q0), training)

    def test_invalid_or_ambiguous_query_is_rejected(self):
        tokens = list(data.render_query(1, 2, 0))
        tokens[tokens.index(data.TOKEN_TO_ID["second"])] = data.TOKEN_TO_ID["first"]
        with self.assertRaises(ValueError):
            data.parse_query_oracle(tokens)


class BatchTests(unittest.TestCase):
    def test_shapes_targets_and_allowed_inputs(self):
        for n in (8, 16):
            batch = data.make_batch(10007, 0, n_records=n)
            self.assertEqual(batch.k.shape, (32, n))
            self.assertEqual(batch.tokens.shape, (32, 64))
            self.assertEqual(batch.values.shape, (32, 2))
            self.assertEqual(batch.contributors.shape, (32, 2))
            self.assertEqual(batch.label_mask.dtype, torch.bool)
            oracle_values, oracle_contributors = data.oracle_from_inputs(*batch.model_inputs())
            self.assertTrue(torch.equal(batch.values, oracle_values))
            self.assertTrue(torch.equal(batch.contributors, oracle_contributors))
            self.assertTrue(torch.equal(batch.aggregate, batch.values.sum(-1) % 8))
            self.assertTrue(torch.all(batch.values[:, 0] != batch.values[:, 1]))
            self.assertEqual(len(batch.model_inputs()), 3)
            self.assertTrue(torch.equal(batch.to("cpu").tokens, batch.tokens))

    def test_inputs_do_not_depend_on_auxiliary_supervision(self):
        batches = [data.make_batch(10009, 67, label_fraction=f) for f in (0, .05, 1)]
        self.assertEqual(len({data.input_digest(batch) for batch in batches}), 1)
        self.assertFalse(batches[0].label_mask.any())
        self.assertTrue(batches[2].label_mask.all())
        for batch in batches[1:]:
            self.assertTrue(torch.equal(batch.values, batches[0].values))
            self.assertTrue(torch.equal(batch.contributors, batches[0].contributors))

    def test_target_mutations_cannot_change_model_inputs(self):
        batch = data.make_batch(10037, 3)
        before = data.input_digest(batch)
        batch.values.fill_(7)
        batch.contributors.fill_(0)
        batch.label_mask.logical_not_()
        self.assertEqual(data.input_digest(batch), before)

    def test_family_changes_are_nonaccidental_and_oracle_correct(self):
        for split in data.SPLIT_NAMES[1:]:
            for n in (8, 16):
                views = [data.make_family_batch(70421, 64, n, split, view)
                         for view in range(5)]
                base, reversed_query, selected, unrelated, permuted = views
                for batch in views:
                    values, contributors = data.oracle_from_inputs(*batch.model_inputs())
                    self.assertTrue(torch.equal(batch.values, values))
                    self.assertTrue(torch.equal(batch.contributors, contributors))
                    self.assertEqual(batch.family_ids, base.family_ids)
                    self.assertFalse(batch.label_mask.any())
                self.assertTrue(torch.equal(reversed_query.values, base.values.flip(1)))
                self.assertTrue(torch.equal(reversed_query.k, base.k))
                self.assertTrue(torch.equal(reversed_query.v, base.v))
                self.assertTrue(torch.all(selected.values[:, 0] != base.values[:, 0]))
                self.assertTrue(torch.equal(selected.values[:, 1], base.values[:, 1]))
                self.assertTrue(torch.all(selected.aggregate != base.aggregate))
                self.assertTrue(torch.equal(unrelated.values, base.values))
                self.assertTrue(torch.all((unrelated.v != base.v).sum(-1) == 1))
                self.assertTrue(torch.equal(permuted.values, base.values))
                self.assertTrue(torch.all((permuted.k != base.k).any(-1)))
                for row in range(len(base.family_ids)):
                    old = sorted(zip(base.k[row].tolist(), base.v[row].tolist()))
                    new = sorted(zip(permuted.k[row].tolist(), permuted.v[row].tolist()))
                    self.assertEqual(old, new)

    def test_shortcuts_cannot_pass_complete_families(self):
        base = data.make_family_batch(43210, 256, 8, "test_seen", 0)
        reverse = data.make_family_batch(43210, 256, 8, "test_seen", 1)
        change = data.make_family_batch(43210, 256, 8, "test_seen", 2)
        # Any deterministic query-blind predictor returns identical answers on
        # base/reversal, but the unequal ground-truth ordered pairs are opposite.
        self.assertFalse(torch.any((base.values == reverse.values).all(-1)))
        # Any prefix-blind predictor returns identical answers on base/change,
        # but every family requires a different first value.
        self.assertFalse(torch.any((base.values == change.values).all(-1)))
        first_two = base.v[:, :2]
        self.assertLess(int((first_two == base.values).all(-1).sum()), 64)

    def test_rng_states_are_untouched(self):
        random.seed(12345)
        torch.manual_seed(67890)
        py_state = random.getstate()
        torch_state = torch.random.get_rng_state().clone()
        one = data.make_batch(10007, 104)
        two = data.make_batch(10007, 104)
        self.assertEqual(random.getstate(), py_state)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), torch_state))
        self.assertEqual(data.input_digest(one), data.input_digest(two))

    def test_namespaces_and_source_continuation(self):
        self.assertNotEqual(data.input_digest(data.make_batch(10007, 0, split="train")),
                            data.input_digest(data.make_batch(10007, 0, split="dev")))
        self.assertNotEqual(data.input_digest(data.make_batch(10007, 0)),
                            data.input_digest(data.make_batch(10007, 1)))
        self.assertEqual(data.input_digest(data.make_batch(10007, 7, split="seen")),
                         data.input_digest(data.make_batch(10007, 7, split="test_seen")))
        # A larger direct batch and two ordinary batches address the same history
        # indices; changing chunking in an audit must not change sample content.
        whole = data.make_batch(10009, 0, batch_size=64)
        first = data.make_batch(10009, 0, batch_size=32)
        second = data.make_batch(10009, 1, batch_size=32)
        for name in ("k", "v", "tokens", "values", "contributors", "label_mask"):
            self.assertTrue(torch.equal(getattr(whole, name),
                                        torch.cat((getattr(first, name), getattr(second, name)))))


class ExposureTests(unittest.TestCase):
    def test_exact_nested_auxiliary_label_budget_for_every_fit_seed(self):
        for seed in (10007, 10009, 10037):
            eligible = sum(data.label_eligible(seed, i) for i in range(2700 * 32))
            self.assertEqual(eligible, 4320)
            for block in (0, 1, 17, 999, 4319):
                self.assertEqual(sum(data.label_eligible(seed, block * 20 + j)
                                     for j in range(20)), 1)
        with self.assertRaises(ValueError):
            data.make_batch(10007, 0, label_fraction=.1)

    def test_fresh_panel_disjointness_and_closed_tokens(self):
        for n in (8, 16):
            result = data.audit_split_overlap(954117, size=256, n_records=n)
            self.assertTrue(all(x == 0 for x in result["input_collisions_between_splits"].values()))
            self.assertTrue(all(x == 0 for x in result["held_pair_training_overlap"].values()))
            self.assertTrue(all(x == 0 for x in result["held_layout_training_overlap"].values()))

    def test_exposure_digest_matches_actual_model_input_tape(self):
        import hashlib
        digest = hashlib.sha256()
        eligible = 0
        for step in range(7):
            batch = data.make_batch(10007, step)
            for keys, vals, tokens in zip(batch.k.tolist(), batch.v.tolist(), batch.tokens.tolist()):
                digest.update(bytes((len(keys), *keys, *vals, *tokens)))
            eligible += int(batch.label_mask.sum())
        audit = data.audit_exposure(10007, steps=7)
        self.assertEqual(audit["input_sha256"], digest.hexdigest())
        self.assertEqual(audit["eligible_histories"], eligible)
        self.assertEqual(audit["unique_input_histories"], 7 * 32)
        self.assertEqual(audit["duplicate_input_histories"], 0)
        self.assertEqual(audit["forward_held_pairs_present"], 0)
        self.assertEqual(audit["reverse_held_pairs_present"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
