import collections,csv,json,sys
from pathlib import Path

def summarize(root):
    public={'primary':{},'by_seed':{},'decoding_supplement':{},'by_task':{},'verification':{},'runtime':{}}
    all_results=[]
    for arm in ('U','U_ctx','A0'):
        files=[root/f'{arm}-{seed}.json' for seed in (9001,9011,9029)]
        assert all(p.exists() for p in files),files
        datasets=[json.loads(p.read_text()) for p in files];all_results+=datasets
        rows=[r for d in datasets for r in d['rows']]
        assert len(rows)==288
        def metrics(rs):
            output={}
            for name in ['baseline']+list(rs[0]['interventions']):
                entries=[r['baseline'] if name=='baseline' else r['interventions'][name] for r in rs]
                output[name]={'pairs':len(entries),'both_correct':sum(v['both'] for v in entries),
                              'correct_endpoints':sum(v['correct'] for v in entries),
                              'donor_both':sum(v['donor_both'] for v in entries),
                              'changed_endpoints':sum(sum(a!=b for a,b in zip(v['pred'],r['baseline']['pred'])) for v,r in zip(entries,rs)),
                              'mean_target_log_margin':sum(sum(v['target_log_margin']) for v in entries)/(2*len(entries))}
            return output
        public['primary'][arm]=metrics(rows)
        for d in datasets:public['by_seed'][f"{arm}-{d['seed']}"]=metrics(d['rows'])
        public['by_task'][arm]={t:metrics([r for r in rows if r['task']==t]) for t in ('recall','revision','role','scope')}
        public['verification'][arm]={'pairs':len(rows),'historical_prediction_mismatch_pairs':sum(r['baseline']['pred']!=r['historical_pred'] for r in rows),
                                   'preflight_errors':[d['preflight']['no_op_max_logit_error'] for d in datasets]}
        routing={}
        for label,kind in [('writes',1),('queries',2)]:
            traces=[t for row in rows for t in row['route_trace'] if t['target'][0]==kind]
            routing[label]={'endpoints':len(traces),'correct_role':sum(t['pred'][0]==kind for t in traces),
                            'correct_key':sum(t['pred'][1]==t['target'][1] for t in traces),
                            'correct_role_and_key':sum(t['pred'][0]==kind and t['pred'][1]==t['target'][1] for t in traces)}
        probes=[p for row in rows for p in row['codebook']]
        routing['codebook']={'rows':len(probes),'nearest_code_correct':sum(p['nearest']==p['target'] for p in probes),'zero_rows':sum(p['norm']==0 for p in probes)}
        public['primary'][arm]['routing_diagnostics']=routing
    for arm in ('U','U_ctx'):
        datasets=[json.loads((root/f'decode-{arm}-{seed}.json').read_text()) for seed in (9001,9011,9029)]
        all_results+=datasets;rows=[r for d in datasets for r in d['rows']]
        result={}
        for name in rows[0]['measures']:
            vals=[r['measures'][name] for r in rows]
            result[name]={'pairs':len(rows),'both_correct':sum(v['both'] for v in vals),'correct_endpoints':sum(v['correct'] for v in vals),
                          'mean_target_log_margin':sum(sum(v['target_log_margin']) for v in vals)/(2*len(vals))}
        result['historical_mismatch_pairs']=sum(r['measures']['native']['pred']!=r['historical_pred'] for r in rows)
        result['query_split_mismatch_pairs']=sum(r['measures']['native']['pred']!=r['unsplit_query_pred'] for r in rows)
        result['by_seed']={str(d['seed']):{name:sum(r['measures'][name]['both'] for r in d['rows']) for name in rows[0]['measures']} for d in datasets}
        result['gold_vs_wrong_endpoint_transitions']={
            'gold_only_correct':sum(a==y and b!=y for r in rows for a,b,y in zip(r['measures']['gold_corrected_routing']['pred'],r['measures']['wrong_payload_corrected_routing']['pred'],r['target'])),
            'wrong_only_correct':sum(a!=y and b==y for r in rows for a,b,y in zip(r['measures']['gold_corrected_routing']['pred'],r['measures']['wrong_payload_corrected_routing']['pred'],r['target']))}
        public['decoding_supplement'][arm]=result
    public['runtime']={'sum_job_wall_seconds':sum(d['runtime_seconds'] for d in all_results),'sum_process_cpu_seconds':sum(d['cpu_seconds'] for d in all_results),'note':'Jobs overlap; summed wall times are not elapsed campaign time. Retrieval, packaging, audit and tests excluded.'}
    public['verification']['primary_model_episode_pairs']=864
    public['verification']['primary_answer_endpoints']=1728
    public['verification']['supplement_pairs']=576
    public['audit']=json.loads((root/'audit.json').read_text())
    # Suppress exact suffix observations and evaluation identities from public summary.
    for v in public['audit']['local_interface_aliasing'].values():v.pop('suffixes',None)
    (root/'summary.json').write_text(json.dumps(public,indent=2))
    with (root/'comparison.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['panel','architecture','intervention','pairs','both_correct','correct_endpoints'])
        for panel in ('primary','decoding_supplement'):
            for arm,results in public[panel].items():
                for name,v in results.items():
                    if isinstance(v,dict) and 'pairs' in v:w.writerow([panel,arm,name,v['pairs'],v['both_correct'],v['correct_endpoints']])
    print(json.dumps({'primary':{arm:{k:v['both_correct'] for k,v in data.items() if 'both_correct' in v} for arm,data in public['primary'].items()},'decode':public['decoding_supplement'],'verification':public['verification']},indent=2))

if __name__=='__main__':summarize(Path(sys.argv[1]))
