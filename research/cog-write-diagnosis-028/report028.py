from held028 import *
import hashlib,io,zipfile
def read(p):return json.loads(p.read_text())
def summary():
    out={}
    data=[read(ROOT/f'audit-{s}.json') for s in SEEDS]
    levels={k:np.array([d['flags'][k] for d in data],bool) for k in data[0]['flags']}
    baseline=levels['original'][:,:,:,0].all(2)
    out['oracle']={}
    for k,a in levels.items():
        pairs=a[:,:,:,0].all(2)
        out['oracle'][k]=dict(reversed=int(pairs.sum()),rescued=int((pairs&~baseline).sum()),lost=int((~pairs&baseline).sum()),other_three=int(a[:,:,:,1:].all((2,3)).sum()),strict=int(a.reshape(3,64,2,2,4).all((2,3,4)).sum()))
    t=np.array([d['telemetry'] for d in data])[~baseline]
    out['failed_episode_means']=t.mean(0).tolist()
    out['failed_fraction_intended_strongest']=(np.abs(t[:,:,2])>t[:,:,3]).mean(0).tolist()
    traces=np.concatenate([read(ROOT/f'latch-{s}.json') for s in SEEDS])
    out['latch']=[int(traces[:,2].min()),int(traces[:,2].max()),float(np.abs(traces[:,0]-traces[:,1]).max())]
    for prefix in ('dev','held','length'):
        group={}
        for tag in sorted({f.stem.split('-')[-1] for f in ROOT.glob(prefix+'-*.json')}):
            ds=[read(ROOT/f'{prefix}-{seed}-{tag}.json') for seed in SEEDS]
            group[tag]={}
            for k in ds[0]:
                if k=='chunk_error':group[tag][k]=max(d[k] for d in ds);continue
                a=np.array([d[k] for d in ds],bool)
                group[tag][k]=dict(reversals=a[:,:,:,:,0].all(3).sum((1,2)).tolist(),strict=a.all((2,3,4)).sum(1).tolist())
        out[prefix]=group
    out['keys']={}
    for tag in ('101','201','c11'):
        ds=[read(ROOT/f'keys-{s}-{tag}.json') for s in SEEDS]
        out['keys'][tag]={}
        for k in ds[0]:
            a=np.array([d[k] for d in ds]);diff=a[:,:,0]-a[:,:,1]
            out['keys'][tag][k]=[int((diff>1e-6).sum()),float(diff.mean())]
    out['ablation']={k:int(sum(np.array(read(ROOT/f'ablate-{s}.json')[k])[:,:,:,0].all(2).sum() for s in SEEDS)) for k in ('normal','mute','invert')}
    out['gain']={k:np.concatenate([read(ROOT/f'gain-{s}.json')[k] for s in SEEDS]).mean(0).tolist() for k in ('short','long')}
    def flags(tag):
        return np.array([read(ROOT/f'held-{s}-{tag}.json')['short_far'] for s in SEEDS],bool)[:,:,:,:,0].all(3).sum(2)
    delta=(flags('c11')-flags('c00')).sum(0)
    draws=delta[np.random.default_rng(28541).integers(48,size=(10000,48))].sum(1)
    out['paired_gain_conditional_95']=[int(delta.sum()),*np.percentile(draws,[2.5,97.5]).tolist()]
    def rank(tag):
        d=out['dev'][tag];return tuple(sum(sum(d[k][m]) for k in ('near_novel','far_novel')) for m in ('strict','reversals'))
    out['signed_stage_selected']=max(('c00','c01','c10','c11'),key=rank)
    (ROOT/'summary.json').write_text(json.dumps(out,indent=2))
    return out
def package():
    result=summary()
    assert len(result['dev'])==16 and len(result['held'])==10 and len(result['length'])==3
    tags=['201',result['signed_stage_selected']]
    files=sorted(list(ROOT.glob('*.py'))+list(ROOT.glob('*.md'))+list(ROOT.glob('*.json'))+[ROOT/f'{s}-{t}.pt' for t in tags for s in SEEDS])
    archive=Path('/mnt/data/COG_028_write_diagnosis.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for f in files:z.write(f,f.name)
        z.writestr('hashes.json',json.dumps({f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files}))
    with zipfile.ZipFile(archive) as z:
        for f,h in json.loads(z.read('hashes.json')).items():assert hashlib.sha256(z.read(f)).hexdigest()==h
        data,short,long=cases()
        for t in tags:
            for seed in SEEDS:
                m=load(seed,t);m.load_state_dict(torch.load(io.BytesIO(z.read(f'{seed}-{t}.pt')),weights_only=True))
                assert evaluate(m,'match','far',data[:4],short[:4],True)==read(ROOT/f'held-{seed}-{t}.json')['short_far'][:4]
    print('Six checkpoint replays verified.')
if __name__=='__main__':
    torch.set_num_threads(1);package()
