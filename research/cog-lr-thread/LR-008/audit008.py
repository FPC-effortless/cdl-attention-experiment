import json,itertools,glob,hashlib
from pathlib import Path
import numpy as np
R=Path(__file__).parent;C=4
PERMS=np.array(list(itertools.permutations(range(C))));SHIFTS=np.array(list(itertools.product(range(-1,2),repeat=2)))
def check_data(b):
    f=np.load(R/('test008b.npz' if b else 'test008.npz'));s=json.load(open(R/('split_b.json' if b else 'split.json')));train={tuple(r) for r in s['train']};combo={tuple(r) for r in s['combination']};trp=set(s['train_perms']);tep=set(s['test_perms']);trs=set(s['train_shifts']);tes=set(s['test_shifts']);assert train.isdisjoint(combo) and trp.isdisjoint(tep) and trs.isdisjoint(tes); pools={'id':train,'combination':combo,'permutation':set(itertools.product(tep,trs)), 'geometry':set(itertools.product(trp,tes)),'both':set(itertools.product(tep,tes)),'larger':combo}
    total=0;unique=0;families={}
    for name in (*pools,*(('many_to_one','nonlinear') if b else ())):
        x,y,ops=f[name+'_x'],f[name+'_y'],f[name+'_ops'];assert len(x)==1024
        if name in pools:assert set(map(tuple,ops))<=pools[name]
        # Independently reconstruct every generated target using index coordinates rather than np.roll.
        n,_,h,w=x.shape; rr,cc=np.indices((h,w)); unq=0
        for i,op in enumerate(ops):
            if name=='nonlinear':
                a,z=op;dy,dx=SHIFTS[a];ey,ex=SHIFTS[z];exp=(x[i,:, (rr-dy)%h,(cc-dx)%w]+x[i,:, (rr-ey)%h,(cc-ex)%w])%4;exp=exp.transpose(2,0,1)
            else:
                colors,sh=(op[:4],op[4]) if name=='many_to_one' else (PERMS[op[0]],op[1]);dy,dx=SHIFTS[sh];exp=colors[x[i,:, (rr-dy)%h,(cc-dx)%w]].transpose(2,0,1)
            assert np.array_equal(exp,y[i]),(name,i,exp.shape,y[i].shape)
        if name in pools:
            # Independent generating-family oracle: enumerate ONLY in audit; never supplied to model.
            count=np.zeros(n,dtype=int)
            for dy,dx in SHIFTS:
                z=x[:,:2][:,:, (rr-dy)%h,(cc-dx)%w]
                for p in PERMS:count+=np.all(p[z]==y[:,:2],axis=(1,2,3))
            assert np.all(count>=1); unq=int((count==1).sum());unique+=unq
        total+=n;families[name]={'episodes':n,'unique_generating_family_rule':unq if name in pools else None}
    x,y=f['combination_x'],f['counter_y'];ops=f['counter_ops'];h,w=x.shape[-2:];rr,cc=np.indices((h,w))
    for i,(p,sh) in enumerate(ops):
        dy,dx=SHIFTS[sh];assert np.array_equal(PERMS[p][x[i,:, (rr-dy)%h,(cc-dx)%w]].transpose(2,0,1),y[i])
    total+=len(ops)
    return f,total,unique,families

def check_scores(b,f):
    fs=sorted(R.glob('b_*.json' if b else '*_81*.json'));num=0;rows=[]
    for file in fs:
        a=json.load(open(file));p=np.load(R/(file.stem+'_pred.npz'));ts=a['test'] if b else {'0':a['test']}
        for c,t in ts.items():
            for name,v in t.items():
                if name=='counter_paired':continue
                key=f'{c}_{name}' if b else name;pr=p[key];y=f['counter_y' if name=='counter' else ('combination_y' if name in ('zero','swap') else name+'_y')][:,2];correct=pr==y;assert int(correct.sum())==v['cells_correct'];assert int(correct.all((1,2)).sum())==v['correct'];assert len(pr)==v['n'];num+=len(pr)
                if 'prediction_changed' in v:
                    orig=p[f'{c}_combination' if b else 'combination'];assert int((orig!=pr).any((1,2)).sum())==v['prediction_changed']
            orig=p[f'{c}_combination' if b else 'combination'];counter=p[f'{c}_counter' if b else 'counter'];y=f['combination_y'][:,2];cy=f['counter_y'][:,2];changed=(y!=cy).any((1,2));v=t['counter_paired'];assert int(changed.sum())==v['changed_target'];assert int((changed&(orig==y).all((1,2))&(counter==cy).all((1,2))).sum())==v['both_correct']
        rows.append(a)
    return rows,num
out={}
for b in (False,True):
    f,total,unique,families=check_data(b);rows,n=check_scores(b,f);out['B' if b else 'A']={'dataset_episodes_audited':total,'unique_generating_family_rule':unique,'families':families,'prediction_records_audited':n,'runs':len(rows),'training_episodes':sum(a['episodes'] for a in rows)}
print(json.dumps(out,indent=2));(R/'audit.json').write_text(json.dumps(out,indent=2))
