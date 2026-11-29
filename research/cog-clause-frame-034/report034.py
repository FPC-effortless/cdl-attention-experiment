from pathlib import Path
import json,numpy as np,hashlib,zipfile
root=Path(__file__).resolve().parent
seeds=(9731,9743,9769)
def read(p):return json.loads(p.read_text())
def files(stage):return [read(root/f'{stage}-{s}.json') for s in seeds]
def metrics(ds):
    if isinstance(ds[0],dict):return {k:metrics([d[k] for d in ds]) for k in ds[0]}
    a=np.array(ds);return a.sum((0,1)).tolist() if a.ndim==3 else float(a.max())
def paired(ds,ref,k):
    diff=np.array([d[k] for d in ds])-np.array([d[k] for d in ref]);v=diff.sum(0);n=len(v);i=np.random.default_rng(34682).integers(n,size=(10000,n))
    return {'delta':v.sum(0).tolist(),'interval':np.percentile(v[i].sum(1),[2.5,97.5],axis=0).T.tolist(),'by_seed':diff.sum(1).tolist()}
def main():
    d=files('test');b=[v['parent'] for v in d];out={'panelA':metrics(d),'positive':metrics(files('positive-test')),'residual':metrics(files('residual-test')),'stress':metrics(files('stress')),'pairedA':{}}
    variants={'veto':[v['pooled'] for v in d],'positive':files('positive-test'),'residual':files('residual-test')}
    for tag,v in variants.items():out['pairedA'][tag]={k:paired(v,b,k) for k in v[0]}
    confirm={}
    for name in ('parent','broad','pooled','positive','residual'):
        ds=[read(root/f'confirm-{s}-{name}.json') for s in seeds];confirm[name]=metrics(ds)
    out['panelB']=confirm
    aud=files('audit');out['events']={}
    for k in aud[0]:
        a=np.array([d[k] for d in aud]);out['events'][k]=[]
        for e in a.transpose(2,0,1,3):
            out['events'][k].append({'changed':int((e[...,0]>1e-4).sum()),'matches_header_word':int((e[...,1]>.9999).sum()),'matches_rule':int((e[...,2]>.9999).sum()),'matched_rule_before':int((e[...,3]>.9999).sum())})
    out['causal_replay']=metrics(files('replay'));me=files('mechanism')
    out['mechanism']={k:{v:{'counts':np.array([d[k][v]['counts'] for d in me]).sum(0).tolist(),'gains':np.array([d[k][v]['gain'] for d in me]).mean(0).tolist()} for v in me[0][k]} for k in me[0]}
    gs=files('graft');out['transplants']={k:{v:np.array([d[k][v] for d in gs]).sum(0).tolist() for v in gs[0][k]} for k in gs[0]}
    (root/'summary.json').write_text(json.dumps(out,indent=2))
    return out
def pack():
    dest=Path('/mnt/data/COG_034_clause_frame.zip');hashes={}
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(root.iterdir()):
            if f.suffix in ('.py','.md','.pt','.json'):
                data=f.read_bytes();hashes[f.name]=hashlib.sha256(data).hexdigest();z.writestr(f.name,data)
        z.writestr('SHA256.json',json.dumps(hashes,indent=2))
    with zipfile.ZipFile(dest) as z:assert z.testzip() is None and all(hashlib.sha256(z.read(k)).hexdigest()==h for k,h in hashes.items())
    print(len(hashes),dest.stat().st_size)
if __name__=='__main__':main();pack()
