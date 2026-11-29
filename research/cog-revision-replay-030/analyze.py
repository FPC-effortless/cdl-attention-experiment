"""Keep different people, temporal transitions, and intervention gains identifiable."""
import json
from pathlib import Path
from collections import Counter
import numpy as np
root=Path(__file__).resolve().parent
files=[json.loads((root/f'replay-{seed}.json').read_text()) for seed in (9731,9743,9769)]
labels=np.array([d['labels'] for d in files]);ok={k:np.array([d['predictions'][k] for d in files])==labels for k in files[0]['predictions']}
fin=ok['final'];target=fin[...,0].all((2,3));strict=fin.all((2,3,4));selected=target&~strict
assert (target.sum(),strict.sum(),selected.sum())==(93,14,79)
def count(x):return int(np.sum(x))
summary={}
for label,worlds in [('selected',selected),('whole_panel',np.ones_like(selected))]:
    failures=Counter();affected={};mixed=[]
    failed=(~fin)&worlds[:,:,None,None,None]
    def add(k,mask):
        mask=mask&failed;failures[k]=count(mask);affected[k]=count(mask.any((2,3,4)));mixed.append(mask)
    role=np.arange(4)[None,None,None,None,:]
    early=role==1;late=role>=2
    add('earlier_already_wrong_pre_and_post',early&~ok['pre']&~ok['post'])
    add('earlier_new_loss_at_revision_rescued_by_block',early&ok['pre']&~ok['post']&ok['post_clause'])
    add('earlier_new_loss_at_revision_persists_with_block',early&ok['pre']&~ok['post']&~ok['post_clause'])
    add('earlier_correct_post_lost_later',early&ok['post'])
    add('later_wrong_at_own_fact',late&~ok['own'])
    add('later_correct_at_own_fact_lost_by_end',late&ok['own'])
    assert np.array_equal(sum(x.astype(int) for x in mixed),failed&(role>0))
    totals={}
    interventions={}
    for k,a in ok.items():
        v=a[worlds];totals[k]=dict(others=[count(v[...,i]) for i in (1,2,3)],strict=count(v.all((1,2,3))))
        baseline=fin if k.startswith('final') else ok['post'] if k.startswith('post') else ok['pre']
        interventions[k]=dict(fixes=[count((a&~baseline)[worlds][...,i]) for i in (1,2,3)],breaks=[count((~a&baseline)[worlds][...,i]) for i in (1,2,3)])
    timing=ok['final_oracle_both'][worlds].all((1,2,3));normal=fin[worlds].all((1,2,3))
    rs=dict(worlds=count(worlds),failed_answers=dict(failures),affected_worlds=affected,totals=totals,interventions=interventions,strict_timing_fixes=count(timing&~normal),strict_timing_harms=count(~timing&normal))
    masks={'late_immediate':(role>=2)&~ok['own'],'post_to_final_early':early&ok['post'],'third_lost':(role==2)&ok['own']}
    for key,mask in masks.items():
        mask=mask&failed
        rs[key]={k:count(mask&v) for k,v in ok.items() if k.startswith('final_')}
    rs['failure_by_owner_rule']=[np.sum(failed[worlds][...,i],axis=(0,1)).tolist() for i in (1,2,3)]
    summary[label]=rs
(root/'summary.json').write_text(json.dumps(summary,indent=2))
