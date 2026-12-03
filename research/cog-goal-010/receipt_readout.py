"""Replay a public receipt-to-candidate rule at the one final action of each probe."""

import argparse
from collections import defaultdict
import json
from pathlib import Path


def choose_scope(first_receipt, offered, fallback_index):
    """Latch the first requested policy read and match its value at action time."""
    if first_receipt and first_receipt['found'] and first_receipt['field'] == 0:
        scope = first_receipt['payload'][0]
        if scope in offered:
            return offered.index(scope), True
    return fallback_index, False


def replay(rows):
    groups = defaultdict(lambda: defaultdict(int))
    for row in rows:
        turns = row['read_trace']
        assert [t['request'] for t in turns] == list(range(5))
        # Scores and world labels enter only after choosing the payload.
        index, used = choose_scope(turns[0]['receipt'],row['candidate_order'],row['payload_index'])
        chosen = row['candidate_order'][index]
        scoped = chosen == row['target_scope']
        start = row['action_index'] == 0
        assert row['joint_success'] == (start and row['scope_correct'])
        counts = groups[(row['model'],row['condition'],row['delay'])]
        counts['cases'] += 1
        counts['valid_public_receipt'] += used
        counts['original_scope_correct'] += row['scope_correct']
        counts['receipt_rule_scope_correct'] += scoped
        counts['original_accepted'] += row['joint_success']
        counts['receipt_rule_accepted'] += start and scoped
        counts['improved'] += start and scoped and not row['joint_success']
        counts['regressed'] += row['joint_success'] and not scoped
    return [dict(model=m,condition=c,delay=d,**counts) for (m,c,d),counts in sorted(groups.items())]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rows',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    with args.rows.open() as handle:
        result = replay(json.loads(s) for s in handle)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
