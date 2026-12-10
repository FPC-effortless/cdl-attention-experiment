"""Adaptive, outcome-selected mechanistic trace of U_ctx seed 9029 permission cases.

This panel is excluded from primary rates. Added after gold final-read rescue
identified all 24 sampled permission pairs as decodable in this checkpoint.
"""
import json,time
from pathlib import Path
import torch
import run as r

def main():
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    root=Path('inputs');m,old,receipt=r.load_terminal(root,'U_ctx',9029)
    routing=r.RoutingIntervention(m);corpus=r.ds.Corpus(root/'corpus','dev');rows=[];start=time.monotonic()
    with torch.inference_mode():
        for panel in old['panels']:
            if panel['task']!='scope':continue
            for original in panel['rows'][:4]:
                x,y,lab,q=r.ds.pair(original['seed'],corpus,panel['length'],panel['task'],panel['held'])
                keys=lab[:,-1,1].tolist()
                last=[int(((lab[s,:,0]==1)&(lab[s,:,1]==k)).nonzero().flatten()[-1]) for s,k in enumerate(keys)]
                record={'episode':original['seed'],'length':panel['length'],'held':panel['held'],'cases':{}}
                for case in ('native','oracle_writes','oracle_writes_guarded'):
                    tracker={'position':0,'events':[]}
                    def hook_for(layer_index):
                        def hook(layer,args):
                            h,ax,pm,state,side=args;pos=tracker['position']
                            # Layer zero advances the position only after layer one
                            # has consumed the same chunk.
                            if layer_index==1:tracker['position']+=h.shape[1]
                            typ,key,val=ax;role=typ.argmax(-1);address=key.argmax(-1)
                            annotated=lab[:,pos:pos+h.shape[1],0]==1
                            if case=='oracle_writes_guarded':
                                suppress=((role==1)|(role==3))&~annotated
                                forced=torch.full_like(typ,-30.);forced[...,0]=30.
                                typ=torch.where(suppress[...,None],forced,typ);role=typ.argmax(-1)
                            if layer_index==0:
                                for s,k in enumerate(keys):
                                    for t in (((role[s]==1)|(role[s]==3))&(address[s]==k)).nonzero().flatten().tolist():
                                        if pos+t>last[s]:tracker['events'].append({'side':s,'position':pos+t,'role':int(role[s,t]),'payload_argmax':int(val[s,t].argmax()),'during_query':pos+t>=x.shape[1]-q})
                            return h,(typ,key,val),pm,state,side
                        return hook
                    handles=[layer.register_forward_pre_hook(hook_for(i)) for i,layer in enumerate(m.base.core.blocks)]
                    try:
                        fields=() if case=='native' else (0,1,2)
                        _,st,_,_=routing.run(x[:,:-q],labels=lab[:,:-q],fields=fields)
                        before=r.codebook_probe(m,st,x,lab,keys)
                        qlab=lab[:,-q:].clone();qlab[:]=r.ds.IGNORE;qlab[:,-1,0]=2;qlab[:,-1,1]=lab[:,-1,1]
                        z,end,_,_=routing.run(x[:,-q:],st,qlab,(0,1))
                        record['cases'][case]={'answer':r.scored(z,y),'before_query':before,'after_query':r.codebook_probe(m,end,x,lab,keys),'overwrites_after_target_record':tracker['events']}
                    finally:
                        for handle in handles:handle.remove()
                rows.append(record)
    routing.close()
    summary={}
    for case in rows[0]['cases']:
        cases=[row['cases'][case] for row in rows]
        summary[case]={'pairs':len(cases),'both_correct':sum(c['answer']['both'] for c in cases),'correct_endpoints':sum(c['answer']['correct'] for c in cases),
                       'endpoints_with_later_history_overwrite':sum(any(e['side']==s and not e['during_query'] for e in c['overwrites_after_target_record']) for c in cases for s in range(2)),
                       'endpoints_with_query_overwrite':sum(any(e['side']==s and e['during_query'] for e in c['overwrites_after_target_record']) for c in cases for s in range(2)),
                       'correct_code_rows_before_query':sum(p['nearest']==p['target'] for c in cases for p in c['before_query']),
                       'correct_code_rows_after_query':sum(p['nearest']==p['target'] for c in cases for p in c['after_query'])}
    result={'scope':'Adaptive outcome-selected permission panel; U_ctx seed 9029 only; all cases use privileged final query routing. Guard blocks only unannotated protected writes by assigning background role, changing internal computation as well as preventing overwrite. Not learned capability.','checkpoint_sha':receipt['sha256'],'wall_seconds':time.monotonic()-start,'summary':summary,'rows':rows}
    Path('results/permission_trace_private.json').write_text(json.dumps(result,indent=2))
    public={k:v for k,v in result.items() if k!='rows'};Path('results/permission_trace_summary.json').write_text(json.dumps(public,indent=2));print(json.dumps(public,indent=2))

if __name__=='__main__':main()
