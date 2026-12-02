"""Exact-store admission trade-off at fixed payload+metadata bytes; no learning."""
from pathlib import Path
import hashlib
import json
import random
from records import RecordStore


def main():
    rows = []
    slots = 120
    for ways in (1, 2, 4, 6):
        for fraction in (.25, .5, .9, 1.2):
            for seed in range(900001, 900017):
                rng = random.Random(seed)
                # Fixed prefix across occupancy levels and identical keys across ways.
                entities = rng.sample(range(10, 2**40), 144)
                owners = [(seed, x, 4) for x in entities[:round(slots*fraction)]]
                store = RecordStore(slots=slots, ways=ways)
                admitted = set()
                rejected = {}
                for i, owner in enumerate(owners):
                    outcome = store.upsert(owner, (i, seed, owner[1], 7), version=1,
                                           kind='goal' if i == 0 else 'fact', authorized=True)
                    if outcome.applied:
                        admitted.add(i)
                    else:
                        rejected[outcome.status] = rejected.get(outcome.status, 0) + 1
                corruption = 0
                for i, owner in enumerate(owners):
                    got = store.get(owner)
                    if i in admitted:
                        corruption += not got.found or (got.record.owner != owner or
                                      got.record.payload != (i, seed, owner[1], 7))
                    else:
                        corruption += got.found
                rows.append({'ways': ways, 'candidate_probe_bound': 2*ways,
                             'requested_fraction': fraction, 'seed': seed,
                             'requests': len(owners), 'admitted': len(admitted),
                             'rejections': len(owners)-len(admitted), 'reasons': rejected,
                             'binding_or_integrity_errors': corruption,
                             'protected_goal_survives': store.get(owners[0]).found,
                             'state_bytes': store.stats['state_bytes'],
                             'serialized_bytes': store.stats['serialized_bytes'],
                             'actual_max_probes': store.stats['max_probes']})
    assert all(r['state_bytes'] == 8712 and r['serialized_bytes'] == 8768 for r in rows)
    assert all(r['actual_max_probes'] <= r['candidate_probe_bound'] for r in rows)
    assert all(r['binding_or_integrity_errors'] == 0 and r['protected_goal_survives'] for r in rows)
    summary = []
    for ways in (1, 2, 4, 6):
        for fraction in (.25, .5, .9, 1.2):
            selected = [r for r in rows if r['ways'] == ways and r['requested_fraction'] == fraction]
            summary.append({'ways': ways, 'probe_bound': 2*ways, 'requested_fraction': fraction,
                            'requests': sum(r['requests'] for r in selected),
                            'rejections': sum(r['rejections'] for r in selected),
                            'binding_or_integrity_errors': sum(r['binding_or_integrity_errors'] for r in selected)})
    out = Path(__file__).parent/'results'
    out.mkdir(exist_ok=True)
    result = {'study': 'fixed-byte exact-record probe sweep', 'slots': slots,
              'state_bytes': 8712, 'serialized_bytes': 8768,
              'seeds': list(range(900001, 900017)), 'summary': summary, 'trials': rows,
              'source_sha256': {n: hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest()
                                for n in ('records.py', 'probe_sweep.py')},
              'learned_routing': False, 'neural_model_evaluated': False,
              'limitations': ['Engineering admission study, not task performance or GPU speed.',
                             'Two hash buckets may coincide; probe bound is an upper bound.',
                             'More probes reduce some collisions but do not guarantee insertion before capacity.',
                             'No eviction, relocation or learned key distribution is evaluated.']}
    (out/'PROBE_SWEEP.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({'state_bytes': result['state_bytes'], 'summary': summary}, indent=2))


if __name__ == '__main__':
    main()
