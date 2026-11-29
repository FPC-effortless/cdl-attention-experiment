from calibrate027 import *
from sealed027 import fresh,DEST
import io,zipfile,hashlib

def read(p):return json.loads(p.read_text())
def stats(a):
    return [int(a[:,:,:,0].all(2).sum()),int(a.all((1,2,3)).sum()),int(a[:,:,:,1:].all((1,2,3)).sum())]

def aggregate():
    # Remove any roster containing an owner used during any 025, 026, or 027 training stream below.
    bad=set()
    for seed in SEEDS:
        for shift,n in [(0,736),(901,160),(2600,128),(2700,320)]:
            bad.update(name for _,ns,*_ in training(seed+shift)[:n] for name in ns)
    records,_,_=fresh()
    keep=np.array([not bad.intersection(ns) for _,ns in records]);assert keep.all()
    summary={'held_worlds_per_seed':int(keep.sum()),'test':{},'held':{},'diagnostics':{},'oracle':{},'collision':{}}
    for prefix in ('test','held','oracle','collision'):
        source=ROOT if prefix=='test' else DEST
        tags=sorted({p.stem.split('-')[2] for p in source.glob(prefix+'-*.json')})
        for tag in tags:
            ds=[read(source/f'{prefix}-{seed}-{tag}.json') for seed in SEEDS]
            if prefix=='collision':
                own=[];unrelated=[]
                for d in ds:
                    rows=np.array(d).reshape(-1,5)
                    for start in range(0,len(rows),16):
                        for later in (0,1):
                            for n,row in enumerate(rows[start+8*later:start+8*(later+1)]):
                                if keep[start//2+n]:
                                    own.append(row[1+int(row[0])]);unrelated.extend(row[1:3])
                summary[prefix][tag]=[float(np.mean(own)),float(np.mean(unrelated))]
                continue
            if prefix=='oracle':
                summary[prefix][tag]={k:int(sum(np.array(d[k])[keep].all(2).sum() for d in ds)) for k in ds[0]}
                continue
            if prefix=='held':
                if tag!='native':
                    diag={}
                    for k in ds[0]['diag']:
                        a=np.concatenate([np.array(d['diag'][k]).reshape(-1,2,2,4)[keep] for d in ds])
                        diff=a[:,:,0]-a[:,:,1]
                        diag[k]=dict(n=int(diff.shape[0]*2),wins=(diff>1e-6).sum((0,1)).tolist(),mean_gap=diff.mean((0,1)).tolist(),mean_match=a[:,:,0].mean((0,1)).tolist())
                    summary['diagnostics'][tag]=diag
                ds=[d['out'] for d in ds]
            result={}
            for k in ds[0]:
                a=np.concatenate([np.array(d[k],bool)[keep] if prefix=='held' else np.array(d[k],bool) for d in ds])
                result[k]=stats(a)
            summary[prefix][tag]=result
    return summary

def finish():
    summary=aggregate()
    assert len(list(ROOT.glob('dev-*.json')))==39 and len(summary['test'])==11 and len(summary['held'])==8 and len(summary['oracle'])==2
    (ROOT/'summary.json').write_text(json.dumps(summary,indent=2))
    paths=sorted(list(ROOT.glob('*.py'))+list(ROOT.glob('*.md'))+list(ROOT.glob('*.json'))+list(ROOT.glob('*-aux11.pt'))+list(ROOT.glob('*-111.pt'))+list(DEST.glob('*.json')))
    archive=Path('/mnt/data/COG_027_circuit_binding.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for f in paths:z.write(f,str(f.relative_to(ROOT)))
        z.writestr('hashes.json',json.dumps({str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths}))
    with zipfile.ZipFile(archive) as z:
        for f,digest in json.loads(z.read('hashes.json')).items():assert hashlib.sha256(z.read(f)).hexdigest()==digest
        for seed in SEEDS:
            for tag,code in [('aux11','011'),('111','111')]:
                m=model(seed,code)
                m.load_state_dict(torch.load(io.BytesIO(z.read(f'{seed}-{tag}.pt')),weights_only=True))
                gold=read(ROOT/f'test-{seed}-{tag}.json')['far_novel']
                assert evaluate(m,'match','far',panels()[1][:4],TEST,True)==gold[:4]
    return summary
if __name__=='__main__':
    torch.set_num_threads(1)
    d=finish();print('worlds/seed',d['held_worlds_per_seed'])
    for arm in d['held']:print(arm,d['held'][arm])
