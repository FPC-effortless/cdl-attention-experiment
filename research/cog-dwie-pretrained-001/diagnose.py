"""Compare correctness on triples reachable from both learned span proposal sets."""
from pathlib import Path
import json,sys
import numpy as np
BASE=Path('../cog-real-relations-002/dwie-benchmark/cog-real-relations')
FOLLOW=BASE.parent/'cog-real-relations-002'
sys.path.insert(0,str(BASE.resolve()))
from train import doc,groups,owners
def domains(row,d):
    g=groups([tuple(z) for z in row['predicted_spans']],d['toks'])
    possible={i for i in owners(g,d) if i is not None}
    return {k for k in d['exact'] if k[0] in possible and k[1] in possible}
def main():
    src=json.loads((BASE/'upstream/dataset/re2docred_test_re.json').read_text())
    fit=json.loads(Path('RESULTS.json').read_text())
    rel={c:i for i,c in enumerate(fit['relation_codes']+fit['unseen'])}
    ds=[doc(d,rel) for d in src]
    rows=[]
    def safe(a,b):return a/max(1,b)
    for seed in (107,113,127):
        c=json.loads((BASE/f'local-{seed}.predictions.json').read_text())
        cp=json.loads((FOLLOW/f'endpoints-{seed}.predictions.json').read_text())
        m=json.loads(Path(f'test-{seed}.json').read_text())
        nums=np.zeros(10,dtype=np.int64)
        for p,q,r,d in zip(c,cp,m,ds):
            assert p['title']==q['title']==r['title']==d['title']
            dc=domains(p,d);dm=domains(r,d)
            scr_c={tuple(z[:3]) for z in q['predictions']}
            scr_m={tuple(z[:3]) for z in r['predictions']}
            assert (scr_c&d['exact'])<=dc and (scr_m&d['exact'])<=dm
            assert len(dm)==r['gold_in_proposals']
            shared=dc&dm
            s=shared&d['cross']
            nums += [len(d['exact']),len(dc),len(dm),len(shared),
                     len(shared&scr_c),len(shared&scr_m),len(s),len(s&scr_c),len(s&scr_m),len(d['cross'])]
        g,cg,mg,sh,cs,ms,xs,xc,xm,gx=map(int,nums)
        rows.append(dict(seed=seed,all_relations=g,cog_reachable=cg,minilm_reachable=mg,
                         jointly_reachable=sh,cog_jointly_reachable_correct=cs,minilm_jointly_reachable_correct=ms,
                         all_cross=gx,jointly_reachable_cross=xs,cog_joint_cross_correct=xc,minilm_joint_cross_correct=xm,
                         cog_recall_jointly_reachable=safe(cs,sh),minilm_recall_jointly_reachable=safe(ms,sh),
                         cog_recall_joint_cross=safe(xc,xs),minilm_recall_joint_cross=safe(xm,xs)))
    out=dict(seeds=rows,means={k:float(np.mean([d[k] for d in rows])) for k in rows[0] if 'recall' in k})
    Path('DIAGNOSTIC.json').write_text(json.dumps(out,indent=2)+'\n');print(out['means'])
if __name__=='__main__':main()
