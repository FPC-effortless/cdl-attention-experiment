"""Match COG-030 answers individually on the original diagnostic panel."""
from study031 import *
@torch.inference_mode()
def replay(seed):
    fit,_,_=panels();m=winner_model(seed,'prefix');coef=scope_fit(m,fit)
    m.load_state_dict(torch.load(ROOT/f'update-{seed}-1-1.pt',weights_only=True),strict=False)
    h=install(m,coef,1,0)
    records,p=sealed();groups={}
    for i,(w,n) in enumerate(records):
        for src in (0,1):
            for j,(t,y) in enumerate(make_rows(w,n,p['7-first'][i],src,'match','far')):
                jobs=[('final',t)]
                if j%4>=2:
                    logs=list(re.finditer(r'Log: +[A-Za-z]+:[0-3]\. ',t))
                    jobs.append(('early',t[:logs[j%4].end()]+t[t.index('What code for '):]))
                for phase,txt in jobs:groups.setdefault(len(txt),[]).append((phase,i,src,j,txt,y))
    f=np.zeros((48,2,2,4),bool);a=np.zeros((48,2,2,2),bool)
    for group in groups.values():
        for i in range(0,len(group),64):
            rows=group[i:i+64];pred=m(s.old.ids([r[4] for r in rows]))[:,-1].argmax(-1).tolist()
            for (phase,i,src,j,txt,y),v in zip(rows,pred):
                if phase=='final':f[i,src,j//4,j%4]=v==y
                else:a[i,src,j//4,j%4-2]=v==y
    h.remove()
    prev=ROOT.parent/'cog-revision-replay-030'
    orig=json.loads((prev/f'replay-{seed}.json').read_text());old=np.array(orig['predictions']['final'])==np.array(orig['labels'])
    acq=json.loads((prev/f'acquisition-{seed}.json').read_text());before=np.array(acq['normal'],bool)
    selected=old[...,0].all((1,2))&~old.all((1,2,3))
    failed=(~old[...,2:])&(~before)&selected[:,None,None,None]
    sensitive=failed&np.array(acq['block_late_comparison'],bool)
    out=dict(correct=[int(a.sum()),int(f[...,0].all(2).sum()),int(f.all((1,2,3)).sum())],of252=int((failed&a).sum()),of150=int((sensitive&a).sum()),previously_correct_lost=int((before&~a).sum()))
    (ROOT/f'original-{seed}.json').write_text(json.dumps(out))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as ex:list(ex.map(replay,SEEDS))
