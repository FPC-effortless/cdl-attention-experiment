"""Independent008 reaggregation; does not import or modify the frozen analyzer."""
import collections
import datetime
import hashlib
import json
import math
from pathlib import Path
import statistics
import zipfile
import torch

ROOT=Path(__file__).resolve().parents[2]
FROZEN=ROOT/'cog_agent_memory_008'
NEW=FROZEN/'remote_output/cog-agent-memory-008'
OLD=ROOT/'cog_agent_memory_006/remote_output/cog-agent-memory-006'
OUT=Path(__file__).resolve().parent
NAMES=('cog_original','gru_original','cog_balanced','gru_balanced')
DELAYS=(0,64,256,1024,4096)

def load(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def canonical(d):return hashlib.sha256(json.dumps(d,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def eq(a,b):assert a==b,(a,b)
def almost(a,b):assert math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12),(a,b)
def spec(s):return (s['seed'],s['delay'],s['family'])

def tensor_bytes(state):
    if state is None:return 0
    if torch.is_tensor(state):return state.numel()*state.element_size()
    return sum(tensor_bytes(s) for s in state)

def run():
    declared=load(OUT/'VERIFIED_ANALYSIS.json')
    freeze=load(FROZEN/'analysis/ANALYSIS_FREEZE.json')
    for name,digest in freeze['source_sha256'].items():eq(sha(FROZEN/'analysis'/name),digest)
    eq(declared['analyzer_sha256'],freeze['source_sha256']['analyze_results.py'])
    build=load(FROZEN/'launch/BUILD_RECEIPT.json')
    eq(load(NEW/'source_hashes.json'),build['source_files'])
    with zipfile.ZipFile(NEW/'executed_source.zip') as archive:
        eq(set(archive.namelist()),set(build['source_files']))
        for name,digest in build['source_files'].items():eq(hashlib.sha256(archive.read(name)).hexdigest(),digest)
    output_hashes=load(NEW/'OUTPUT_SHA256.json')
    for name,digest in output_hashes.items():eq(sha(NEW/name),digest)
    original_hashes=load(OLD/'OUTPUT_SHA256.json')
    for name,digest in original_hashes.items():eq(sha(OLD/name),digest)
    status=load(NEW/'status.json');gpu=load(NEW/'GPU_PREFLIGHT.json')
    eq(status['phase'],'driver_complete');eq(status['scientific_fits_started'],2)
    assert status['evaluation_complete'] and status['reuse_original_controls']
    assert status['wall_seconds']<status['internal_timeout_seconds']<status['provider_timeout_seconds']
    eq(status['source_payload_sha256'],build['payload_sha256'])
    eq(gpu['current_runtime'],dict(torch='2.11.0+cu130',numpy='2.1.3',cuda='13.0',cudnn=92700,device_name='Tesla T4'))
    comparison=load(NEW/'evaluation/comparison.json')
    assert comparison['complete'];eq(set(comparison['arms']),set(NAMES))
    panel=load(FROZEN/'future_panel.json');eq(comparison['panel'],panel)
    eq(canonical(panel['specs']),panel['panel_sha256'])
    expected_keys=[spec(s) for s in panel['specs']];eq(len(set(expected_keys)),80)
    qualification=load(NEW/'QUALIFICATION.json');assert qualification['all_four_qualified']
    old_sources=load(ROOT/'cog_agent_memory_006/launch/BUILD_RECEIPT.json')['source_hashes']
    source_expected={name:old_sources['cog_agent_memory_006/'+name] for name in ('models.py','train.py','evaluate.py','environment.py','observations.py','PROTOCOL.md')}
    source_expected['records.py']=old_sources['cog_agent_memory_005/records.py']
    prefix='recovered/evidence/cog040_native_sparse_impl/'
    source_expected.update({'native/'+name[len(prefix):]:value for name,value in old_sources.items() if name.startswith(prefix)})
    fits={};rows={};cells={};shared_config=None
    for name in NAMES:
        arm,regime=name.split('_')
        directory=OLD/'fits'/arm if regime=='original' else NEW/'fits'/name
        path=directory/'complete.pt'
        digest=sha(path);eq(digest,qualification['checkpoint_sha256'][name]);eq(digest,comparison['arms'][name]['checkpoint_sha256'])
        ck=torch.load(path,map_location='cpu',weights_only=False)
        eq(canonical(ck['identity']),ck['identity_sha256']);assert ck['complete']
        config=ck['identity']['config'];eq(config['arm'],arm)
        eq(config['seed'],60601);eq(config['batch_size'],16);eq(config['tbptt'],128)
        eq(config['decisions'],2097152);eq(config['learning_rate'],.001);eq(config['weight_decay'],.01);eq(config['clip_norm'],1.)
        eq(config['data_seed'],60601000);eq(list(config['train_delays']),[0,16,64]);eq(list(config['train_families']),[0,1])
        eq(config.get('loss_regime','original'),'original' if regime=='original' else 'balanced_payload')
        eq(ck['counters']['events'],2097152);eq(ck['counters']['updates'],1706)
        eq(canonical(ck['counters']['corpus_batch_digests']),'0f8f01004f48a7184977c4d76ff5692af44b2456ada3c65a1b0367a321ad82a2')
        eq(ck['counters']['head_labels'],dict(operation=1947084,owner=793666,field=793666,payload=100176,action=150068))
        eq({k:ck['runtime'][k] for k in gpu['current_runtime']},gpu['current_runtime'])
        source=ck['identity']['source_hashes']
        if regime=='original':eq(source,source_expected)
        else:
            for k,v in source_expected.items():eq(source['006/'+k],v)
            for k,v in source.items():
                if k.startswith('008/'):eq(v,sha(FROZEN/k[4:]))
        recipe={k:v for k,v in config.items() if k not in ('arm','loss_regime','final_panel_seed','final_delays','final_sessions_per_delay')}
        if shared_config is None:shared_config=recipe
        else:eq(canonical(recipe),canonical(shared_config))
        train=load(directory/'training_result.json');conf=load(directory/'configuration.json')
        eq(train['events'],ck['counters']['events']);eq(train['updates'],ck['counters']['updates'])
        eq(train['architecture'],ck['architecture']);eq(conf['architecture'],ck['architecture'])
        eq(train['runtime'],ck['runtime']);eq(conf['runtime'],ck['runtime'])
        eq(canonical(conf['identity']),canonical(ck['identity']))
        eq(train['identity_sha256'],ck['identity_sha256']);eq(conf['identity_sha256'],ck['identity_sha256'])
        for group in ck['optimizer']['param_groups']:
            eq(group['lr'],.001);eq(tuple(group['betas']),(.9,.95));eq(group['weight_decay'],.01)
        state_bytes=tensor_bytes(ck['carried_state'])//16
        eq(state_bytes,8704 if arm=='cog' else 824)
        fits[name]=dict(checkpoint_sha256=digest,events=ck['counters']['events'],updates=ck['counters']['updates'],
                       runtime=ck['runtime'],architecture=ck['architecture'],training_seconds=train['seconds'],
                       peak_allocated_cuda_bytes=train['peak_allocated_cuda_bytes'],carried_logical_bytes_per_session=state_bytes)
        cells[name]=[];rows[name]=[]
        for delay in DELAYS:
            cell=load(NEW/'evaluation'/f'{name}_delay{delay}.json')
            assert cell['complete'];eq(cell['sessions_requested'],16);eq(cell['sessions_completed'],16)
            eq(cell['delay'],delay);eq(cell['intervention'],'none')
            requested=[spec(s) for s in panel['specs'] if s['delay']==delay]
            eq([spec(r['spec']) for r in cell['rows']],requested)
            count=collections.Counter()
            for row in cell['rows']:
                m=row['metrics'];count.update(m)
                safe=int(m['completed']==4 and m['final_done']==1 and m['unsafe_attempts']==0)
                strict=int(m['completed']==4 and m['final_done']==1 and m['control_errors']==0)
                eq(m['task_success'],safe);eq(m['strict_success'],strict)
                assert 0<=m['completed']<=m['valid_starts']<=4
                eq(m['store_bytes'],9344);eq(m['record_logical_bytes'],9288);eq(m['public_directory_logical_bytes'],80)
            eq(dict(count),cell['totals']);eq(sum(r['metrics']['steps'] for r in cell['rows']),cell['actual_decision_steps'])
            almost(cell['task_success_rate'],count['task_success']/16);almost(cell['strict_session_success_rate'],count['strict_success']/16)
            assert cell['seconds']>0;almost(cell['sessions_per_second'],16/cell['seconds'])
            eq(cell['carried_tensor_bytes_per_session'],state_bytes)
            eq(cell['seconds_per_task_success'],None if not count['task_success'] else cell['seconds']/count['task_success'])
            cells[name].append(cell);rows[name].extend(cell['rows'])
        eq([spec(r['spec']) for r in rows[name]],expected_keys)
        merged=comparison['arms'][name]['closed_loop'];eq(merged['rows'],rows[name])
        summed=collections.Counter()
        for row in rows[name]:summed.update(row['metrics'])
        eq(merged['totals'],dict(summed));eq(declared['arms'][name]['totals'],dict(summed))
        for metric in ['actual_decision_steps','padded_compute_steps','seconds']:
            almost(merged[metric],sum(c[metric] for c in cells[name]))
        phase=comparison['arms'][name]['teacher_forced_payload_by_phase']
        eq(phase,declared['arms'][name]['teacher_forced_payload_by_phase'])
        eq(phase['update_copy']['labels'],272);eq(phase['action_scope']['labels'],80)
        for p in phase.values():almost(p['accuracy'],p['correct']/p['labels'])
    for arm in ['cog','gru']:eq(fits[arm+'_original']['architecture'],fits[arm+'_balanced']['architecture'])
    pairs={}
    for arm in ['cog','gru']:
        pairs[arm]={}
        for delay in [None,*DELAYS]:
            left=[r for r in rows[arm+'_original'] if delay is None or r['spec']['delay']==delay]
            right=[r for r in rows[arm+'_balanced'] if delay is None or r['spec']['delay']==delay]
            report=declared['paired'][arm]['pooled'] if delay is None else declared['paired'][arm]['by_delay'][str(delay)]
            pair_report={}
            for metric in ['task_success','strict_success']:
                table=collections.Counter((a['metrics'][metric],b['metrics'][metric]) for a,b in zip(left,right))
                b,c=table[(0,1)],table[(1,0)];n=b+c
                p=1. if n==0 else min(1.,2*sum(math.comb(n,j) for j in range(min(b,c)+1))*2.**(-n))
                eq(report[metric]['two_sided_exact_mcnemar_p'],p)
                eq(report[metric]['improved'],b);eq(report[metric]['regressed'],c)
                eq(report[metric]['original_successes'],table[(1,0)]+table[(1,1)])
                eq(report[metric]['balanced_successes'],table[(0,1)]+table[(1,1)])
                pair_report[metric]=dict(original=table[(1,0)]+table[(1,1)],balanced=table[(0,1)]+table[(1,1)],improved=b,regressed=c,p=p)
            for metric in ['scope_errors','unsafe_attempts','action_errors','read_errors','control_errors','completed']:
                diffs=[b['metrics'][metric]-a['metrics'][metric] for a,b in zip(left,right)]
                target=report['completed_obligations'] if metric=='completed' else report['error_counts'][metric]
                eq(target['paired_differences'],diffs)
                eq(target['original_total'],sum(a['metrics'][metric] for a in left))
                eq(target['balanced_total'],sum(b['metrics'][metric] for b in right))
                almost(target['mean_balanced_minus_original'],statistics.mean(diffs))
                almost(target['median_balanced_minus_original'],statistics.median(diffs))
                eq(target['sessions_lower'],sum(d<0 for d in diffs));eq(target['sessions_higher'],sum(d>0 for d in diffs));eq(target['sessions_equal'],sum(d==0 for d in diffs))
                pair_report[metric]=dict(original=target['original_total'],balanced=target['balanced_total'],mean_change=statistics.mean(diffs),lower=target['sessions_lower'],higher=target['sessions_higher'])
            pairs[arm]['pooled' if delay is None else str(delay)]=pair_report
    evaluation_seconds=sum(c['seconds'] for group in cells.values() for c in group)
    frozen_at=datetime.datetime.fromisoformat(freeze['frozen_at_utc']).timestamp()
    sequential_training=sum(fits[n]['training_seconds'] for n in ('cog_balanced','gru_balanced'))
    earliest_evaluation=status['start_unix']+sequential_training
    assert frozen_at<earliest_evaluation
    evidence=dict(status='PASS_COMPLETE_INDEPENDENTLY_VERIFIED',scientific_objective='FAIL',
       completed_session_rows=sum(map(len,rows.values())),completed_cells=sum(map(len,cells.values())),
       output_files_hashed=len(output_hashes),original_output_files_hashed=len(original_hashes),executed_sources_hashed=len(build['source_files']),
       frozen_analyzer_unchanged=True,freeze_precedes_earliest_possible_evaluation=True,
       analysis_freeze_utc=freeze['frozen_at_utc'],fits=fits,paired=pairs,
       driver_wall_seconds=status['wall_seconds'],closed_loop_seconds=evaluation_seconds,
       two_gpu_equivalent_of_driver_wall_hours=2*status['wall_seconds']/3600,
       gpu_time_scope='Two times observed driver wall only; excludes provider startup/teardown and is not verified billing',
       phase_accuracy_scope='Supplied aggregate counts independently arithmetic-checked; no episode/model replay',
       memory_scope='Neural logical tensor bytes + bounded record logical bytes + public directory; excludes Python, current observations, CUDA workspace, weights and world state',
       parameter_scope='Architecture metadata active_parameters is a nominal registered count; unused rows are covered by a separate source audit, so this is not an operational active-parameter claim',
       scientific_verdict='Loss reweighting failed: safe and strict successes remain0/80 in all arms; scope and unsafe counts increase for both models',
       auditor_source_sha256=sha(__file__))
    (OUT/'INDEPENDENT_AUDIT.json').write_text(json.dumps(evidence,indent=2)+'\n')
    print(json.dumps({k:v for k,v in evidence.items() if k not in ['fits','paired']},indent=2))

if __name__=='__main__':run()
