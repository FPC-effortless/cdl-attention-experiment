"""Recompute three predeclared scope choices from saved permutation logits."""

import argparse
from collections import Counter
from itertools import permutations
import json
from math import fsum, isfinite
from pathlib import Path
from statistics import median


def argmax(scores):
    return max(range(len(scores)), key=scores.__getitem__)


def decide(history, orders):
    logits = history['payload_logits']
    if len(logits) != 24 or any(len(v) != 4 or not all(map(isfinite, v)) for v in logits):
        raise ValueError('Expected 24 finite four-way score vectors')
    choices = [argmax(v) for v in logits]
    if choices != history['choices']:
        raise ValueError('Raw logits disagree with recorded choices')
    semantic_choices = [order[i] for order, i in zip(orders, choices)]
    original = history['order_index']
    if orders[original] != history['original_order']:
        raise ValueError('Original action ordering does not match its index')
    canonical = orders.index([0, 1, 2, 3])
    mean_logits = [fsum(v[order.index(value)] for v, order in zip(logits, orders)) / 24
                   for value in range(4)]
    best = max(mean_logits)
    tied = [value for value, score in enumerate(mean_logits) if score == best]
    target = history['actual_scope']
    return dict(seed=history['seed'], target=target, original=semantic_choices[original],
                original_correct_over_orders=semantic_choices.count(target),
                canonical_choice=semantic_choices[canonical],
                averaged_choice=min(tied), averaged_top_ties=tied,
                aligned_mean_logits=mean_logits,
                averaged_margin=best-sorted(mean_logits)[-2])


def analyze(data):
    orders = data['orders']
    if {tuple(order) for order in orders} != set(permutations(range(4))) or len(orders) != 24:
        raise ValueError('Incomplete order panel')
    by_model = {}
    paired_ids = None
    for name, samples in data['predictions'].items():
        ids = [(s['seed'], s['actual_scope']) for s in samples]
        if len({seed for seed, _ in ids}) != 32 or Counter(target for _, target in ids) != {i:8 for i in range(4)}:
            raise ValueError('Incomplete or unbalanced history panel')
        if paired_ids is not None and paired_ids != ids:
            raise ValueError('Unpaired histories')
        paired_ids = ids
        rows = [decide(sample, orders) for sample in samples]
        summary = {'histories':len(rows), 'mean_original_correct_over_orders':
                   sum(row['original_correct_over_orders'] for row in rows)/(24*len(rows)),
                   'exact_tie_histories':sum(len(row['averaged_top_ties'])>1 for row in rows),
                   'median_averaged_logit_margin':median(row['averaged_margin'] for row in rows)}
        summary['original_order_correct'] = sum(row['original'] == row['target'] for row in rows)
        for key in ('canonical_choice','averaged_choice'):
            summary[key+'_correct'] = sum(row[key] == row['target'] for row in rows)
            changes = [int(row[key]==row['target']) - row['original_correct_over_orders']/24 for row in rows]
            summary[key+'_paired_change_pp'] = 100*fsum(changes)/len(changes)
        by_model[name] = {'summary':summary,'rows':rows}
    return by_model


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = analyze(json.loads(args.results.read_text()))
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v['summary'] for k,v in result.items()},indent=2))
