"""Reaggregate choice/order combinations from saved per-history logits and hashes."""
from collections import Counter
from hashlib import sha256
from itertools import combinations, permutations
import json
from pathlib import Path

folder = Path(__file__).resolve().parent
data = json.loads((folder / 'results.json').read_text())
orders = data['orders']
assert orders == list(map(list, permutations(range(4))))
assert data['script_sha256'] == sha256((folder/'candidate_order.py').read_bytes()).hexdigest()
assert len(set(data['seeds'])) == 32
audit = {}
for name, rows in {**data['predictions'], **data['controls']}.items():
    assert [row['seed'] for row in rows] == data['seeds']
    assert list(sorted(Counter(r['actual_scope'] for r in rows).values())) == [8]*4
    actual = data['summaries'][name]
    total = Counter()
    hist = Counter()
    pair_agree = 0
    max_original_error = 0
    for row, detail in zip(rows, actual['per_history'], strict=True):
        pos = row['choices']
        assert len(pos) == 24 and all(p in range(4) for p in pos)
        if name in data['predictions']:
            assert row['original_order'] == orders[row['order_index']]
            assert pos == [max(range(4),key=vector.__getitem__) for vector in row['payload_logits']]
            assert row['actions'] == [0]*24
            max_original_error = max(max_original_error, row['original_max_abs_logit_error'])
        values = [o[p] for o,p in zip(orders, pos, strict=True)]
        correct = sum(v == row['actual_scope'] for v in values)
        assert correct == detail['correct_orders']
        total.update(correct=correct, order_invariant_index=int(len(set(pos))==1),
                     order_invariant_value=int(len(set(values))==1), all_orders_correct=int(correct==24))
        hist.update(pos)
        pair_agree += sum(x==y for x,y in combinations(values,2))
    assert all(actual['totals'][key]==value for key,value in total.items())
    assert actual['position_histogram'] == [hist[i] for i in range(4)]
    assert actual['semantic_agreeing_pairs'] == pair_agree
    audit[name] = dict(verified_templates=len(rows), verified_order_cases=len(rows)*24, pairs_agree=pair_agree,
                       original_max_abs_logit_error=max_original_error, **total)
for position in range(32):
    rows = [r[position] for r in data['predictions'].values()]
    for key in ('prefix_sha256','action_input_sha256','original_order','actual_scope'):
        assert all(r[key]==rows[0][key] for r in rows)
print(json.dumps(audit, indent=2))
