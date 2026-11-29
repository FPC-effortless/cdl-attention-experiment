from scale037 import *
from fidelity import classify
def summarize(z,t,u):
    p=z['before'];a=z['after'];correct=(p==t)&(a==u);wrong=p!=t
    paired=(correct|(t==u)).all(1);absent=~(p[:,:,None]==t[:,None,:]).any(2)
    return dict(n=len(p),paired=int(paired.sum()),correct=int((p==t).sum()),errors=int(wrong.sum()),absent=int(absent.sum()),strict=int(correct.all(1).sum()),stable=int(((p==a)|(t!=u)).all(1).sum())),np.column_stack((paired,absent.sum(1),correct.all(1)))
def main():
    result={'original':{},'byte':{},'blind':{},'deltas':{},'replay':{},'interventions':{},'history':{}}
    comp=json.loads((root/'audit/comparison.json').read_text())
    for r in comp['results']:
        f=root/'audit'/r['raw'];assert hashlib.sha256(f.read_bytes()).hexdigest()==r['raw_sha256'];z=np.load(f);stats,_=summarize(z,z['targets_before'],z['targets_after']);assert stats['paired']==r['audit']['paired']
        result['original'][f.stem]=stats
    for seed in (9731,9743,9769):
        dd=json.loads((P/f'byte-{seed}.json').read_text());result['byte'][seed]={}
        for k,ds in dd.items():
            res={}
            for mk,v in ds.items():
                totals={};candidates={}
                for i in range(0,len(v['rows']),4):
                    obs=v['rows'][i:i+4];y,p,m=zip(*obs);a=classify(p,y,m,[y]*4)
                    for key,n in a.items():totals[key]=totals.get(key,0)+n
                    accum=candidates.setdefault(len(m[0]),[0,0,0]);accum[0]+=4;accum[1]+=4-a['correct'];accum[2]+=a['absent']
                res[mk]=dict(counts=totals,support=candidates)
            result['byte'][seed][k]=res
    x,y,q=data.build(3000,379115);_,b=data.swap(x,y,q);t=y[y!=-100].reshape(-1,4);u=b[b!=-100].reshape(-1,4);paired={}
    for seed in S:
        vals={}
        for f in sorted(P.glob(f'blind-{seed}-*.npz')):
            tag=f.stem[len(f'blind-{seed}-'):].replace(str(seed)+'-','') if 'epoch' not in f.stem else f.stem.split('epoch-')[-1]
            z=np.load(f);vals[tag],case=summarize(z,t,u);paired[seed,tag]=case
        result['blind'][seed]=vals
        result['history'][seed]=[{k:v for k,v in row.items() if k in ('epoch','dev','clipped_updates','loss')} for row in json.loads((root/paths[seed]/'result.json').read_text())['history']]
        d=json.loads((P/f'replay-{seed}.json').read_text());gold,rank,absent=np.array(d['extra']).T;pred=d['predictions']
        result['replay'][seed]=dict(correct={k:int((np.array(p)==gold).sum()) for k,p in pred.items()},absent=int(absent.sum()),correct_reranked_among_absent=int(((rank==gold)&(absent>0)).sum()))
        for f in ('layer','writes'):
            r=json.loads((P/f'{f}-{seed}.json').read_text());result['interventions'][f'{f}-{seed}']={k:dict(correct=int((a[:,0]==a[:,1]).sum()),absent=int(a[:,2].sum())) for k,v in r.items() for a in [np.array(v)]}
    for test,ref in [('confirm-0','parent'),('confirm-1','confirm-0'),('axis-24-32','confirm-0'),('axis-96-8','confirm-0')]:
        d=np.stack([paired[s,test].astype(int)-paired[s,ref].astype(int) for s in S]).sum(0)
        ix=np.random.default_rng(379128).integers(len(d),size=(2000,len(d)))
        result['deltas'][test+' minus '+ref]=dict(total=d.sum(0).tolist(),ci=np.percentile(d[ix].sum(1),[2.5,97.5],axis=0).T.tolist())
    write('summary.json',result)
if __name__=='__main__':main()
