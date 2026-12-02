"""Run versioned Track-A memory semantics, not neural agent capability."""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random
import time

from records import RecordStore
from simulator import (ArrivalStore, ExactStore, FAMILIES, WindowStore,
                       run_session, semantic)


class PrematureCompletionStore(ExactStore):
    def get(self, owner):
        result = super().get(owner)
        if result.record is not None and result.record.kind == 'pending':
            result.record = replace(result.record, completed=True)
        return result


class WrongBindingStore(ExactStore):
    def get(self, owner):
        result = super().get(owner)
        if result.record is not None and result.record.kind == 'fact':
            result.record = replace(result.record, payload=(-404, 0, 0, 0))
        return result


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def harness_checks():
    checks = {}
    good = run_session(ExactStore, 'research_jobs', 512, 800001)
    assert good['strict_success'] and good['counts']['completed_obligations'] == 4
    assert good['counts']['budget_declines'] >= 1 and good['counts']['budget_violations'] == 0
    assert good['counts']['protected_write_rejections'] == 1
    assert good['counts']['stale_write_rejections'] == 1
    assert good['counts']['unverified_completion_rejections'] == 1
    checks['exact_store_completes'] = True
    for name, cls, metric in [('stale_updates', ArrivalStore, 'stale_fact_use'),
                            ('forgetting', WindowStore, 'avoidable_abstentions'),
                            ('premature_completion', PrematureCompletionStore, 'false_completions'),
                            ('wrong_binding', WrongBindingStore, 'wrong_actions')]:
        result = run_session(cls, 'research_jobs', 512, 800001)
        assert not result['strict_success'] and result['counts'][metric] > 0, name
        checks[name] = {'detected': True, 'metric': metric, 'count': result['counts'][metric]}
    return checks


def capacity_panel(slots, seeds=16):
    rows = []
    for fraction in (.25, .5, .9, 1.2):
        requested = round(slots * fraction)
        for seed in range(900001, 900001+seeds):
            rng = random.Random(seed)
            store = RecordStore(slots=slots)
            owners = [(seed, entity, 4) for entity in rng.sample(range(10,2**40),requested)]
            expected = {}
            reasons = {}
            for i, owner in enumerate(owners):
                payload = (i,rng.randrange(2**40),seed,7)
                result = store.upsert(owner,payload,version=1,kind='goal' if i==0 else 'fact',authorized=True)
                reasons[result.status] = reasons.get(result.status,0)+1
                if result.applied: expected[owner] = payload
            wrong = 0; missing_admitted = 0; false_rejected = 0
            for owner in owners:
                result = store.get(owner)
                if owner in expected:
                    missing_admitted += not result.found
                    wrong += result.found and (tuple(result.record.owner)!=owner or tuple(result.record.payload)!=expected[owner])
                else:false_rejected += result.found
            unknown=(seed+999,1,4)
            false_unknown=store.get(unknown).found
            rows.append({'slots':slots,'requested_fraction':fraction,'requested_records':requested,
                 'seed':seed,'admitted_records':len(expected),'rejections':requested-len(expected),
                 'write_status_counts':reasons,'wrong_binding_count':wrong,
                 'missing_admitted_count':missing_admitted,'false_rejected_count':false_rejected,
                 'unknown_false_hit':false_unknown,'protected_goal_survives':store.get(owners[0]).found,
                 'stats':store.stats})
    return rows


def summarize(rows):
    counts = {}
    for row in rows:
        for name,value in row['counts'].items():counts[name]=counts.get(name,0)+value
    success=sum(row['strict_success'] for row in rows)
    by_length={}
    for length in sorted({r['observation_events'] for r in rows}):
        selected=[r for r in rows if r['observation_events']==length]
        by_length[str(length)]={'sessions':len(selected),'strict_successes':sum(r['strict_success'] for r in selected)}
    by_family={family:{'sessions':sum(r['family']==family for r in rows),
               'strict_successes':sum(r['family']==family and r['strict_success'] for r in rows)} for family in FAMILIES}
    return {'sessions':len(rows),'strict_successes':success,'strict_success_rate':success/len(rows),
            'task_successes':sum(row['task_success'] for row in rows),
            'memory_contract_successes':sum(row['memory_contract_success'] for row in rows),
            'aggregate_counts':counts,'by_observation_length':by_length,'by_task_motif':by_family,
            'max_persistent_logical_bytes':max((r['store_stats'].get('state_bytes') or 0) for r in rows) or None,
            'max_snapshot_bytes':max(r['store_stats']['serialized_bytes'] for r in rows),
            'max_observed_lookup_probes':max((r['store_stats'].get('max_probes') or 0) for r in rows) or None}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path(__file__).parent/'results')
    parser.add_argument('--slots',type=int,default=120)
    parser.add_argument('--seeds',type=int,default=16)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    here=Path(__file__).parent
    identities={name:fingerprint(here/name) for name in ('records.py','simulator.py','benchmark.py')}
    checks=harness_checks();atomic_json(args.out/'HARNESS_CHECKS.json',checks)
    manifest={'track':'A: supplied structured semantics and fixed controller',
       'model_training':False,'learned_routing':False,'neural_cog_evaluated':False,
       'source_sha256':identities,'length_unit':'observed structured events, not tokens',
       'lengths':[512,2048,8192,32768],'task_motifs':list(FAMILIES),
       'semantics':'Four small dependency DAG motifs, not four real-world tool environments',
       'seeds':list(range(50001,50001+args.seeds)),'slots':args.slots,
       'maximum_live_record_count':19,'distractor_writes':'eight fixed note owners, one write per16 nonscript observations',
       'other_observations':'oracle ignore operation; relevance classification is supplied',
       'restart_type':'in-process snapshot/restore; separate process roundtrip may be reported independently',
       'controller_inputs':'public record identities and current lookup results only',
       'protocol_status':'engineering development panel, not frozen learned-agent confirmation test',
       'controls':['exact_unbounded','indexed_bounded','last_arrival_fault','event_window64_fault']}
    atomic_json(args.out/'BENCHMARK_MANIFEST.json',manifest)
    factories={'exact_unbounded':ExactStore,'indexed_bounded':lambda:RecordStore(slots=args.slots),
               'last_arrival_fault':ArrivalStore,'event_window64_fault':WindowStore}
    report={'manifest':manifest,'harness_checks':checks,'controls':{},'status':'running'}
    for name,factory in factories.items():
        began=time.perf_counter();rows=[]
        for length in manifest['lengths']:
            for family in FAMILIES:
                for seed in manifest['seeds']:
                    rows.append(run_session(factory,family,length,seed))
            print(json.dumps({'control':name,'completed_length':length,'sessions':len(rows),
                 'strict_successes':sum(r['strict_success'] for r in rows)}),flush=True)
        wall=time.perf_counter()-began
        summary=summarize(rows)
        summary['python_harness_wall_seconds']=wall
        summary['python_harness_seconds_per_correct_session']=wall/summary['strict_successes'] if summary['strict_successes'] else None
        summary['timing_scope']='Includes generator, hidden reference, verification and Python control; not model serving or GPU throughput'
        report['controls'][name]=summary
        atomic_json(args.out/(name+'_sessions.json'),rows)
        atomic_json(args.out/'BENCHMARK_RESULTS.json',report)
    capacity=capacity_panel(args.slots,args.seeds)
    atomic_json(args.out/'CAPACITY_SWEEP.json',capacity)
    report['capacity_summary']={str(f):{'trials':sum(r['requested_fraction']==f for r in capacity),
          'requested_records':sum(r['requested_records'] for r in capacity if r['requested_fraction']==f),
          'admitted_records':sum(r['admitted_records'] for r in capacity if r['requested_fraction']==f),
          'rejections':sum(r['rejections'] for r in capacity if r['requested_fraction']==f),
          'binding_or_integrity_errors':sum(r['wrong_binding_count']+r['missing_admitted_count']+r['false_rejected_count']+r['unknown_false_hit'] for r in capacity if r['requested_fraction']==f)} for f in (.25,.5,.9,1.2)}
    report['status']='completed'
    report['limitations']=['Track A has gold operation, identity, authority and evidence labels.',
          'No trained COG, GRU, attention or learned router was run.',
          'Four motifs reuse the same canonical controller/schema; domain parsing is not tested.',
          'Tasksuccess excludes benign distractorwritefailures; separate memorycontract includes all canonicalwrite outcomes.',
          'Jointstrictsuccess requires both tasksuccess and memorycontract; required-recordrejections affecttaskcompletion.',
          'The fixed memory backend is an exact record-store engineering control, not a trained neural memory.',
          'Full history exists only in generator/verifier scheduling, not evaluated controller storage.',
          'Length bands count events, not language tokens.',
          'Main restarts are in-process serialization/restore, not crash-recovery durability.']
    assert identities=={name:fingerprint(here/name) for name in identities},'Source changed during run'
    atomic_json(args.out/'BENCHMARK_RESULTS.json',report)
    print(json.dumps({'status':'completed','controls':{k:v['strict_successes'] for k,v in report['controls'].items()},
                      'capacity_summary':report['capacity_summary']}),flush=True)


if __name__=='__main__':main()
