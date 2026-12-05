import collections,csv,hashlib,json,subprocess
from pathlib import Path
import numpy as np
UP=Path('../cog-real-relations-002/dwie-mirror-local')
CUST=Path('../cog-real-relations-002/DWIE_MIRROR_CUSTODY.json')
BUDGET=(4,6,16,64)
def run(k,m,o,paths):
    raw=subprocess.check_output(['./codec',str(k),str(m),str(o),*[str(p) for p in paths]],text=True)
    return [dict(file=Path(a).stem,input=int(b),coded=int(c),replacements=int(d),encode_ms=float(e),decode_ms=float(f))
            for a,b,c,d,e,f in csv.reader(raw.splitlines())]
def rate(b):return 8*sum(x['coded'] for x in b)/sum(x['input'] for x in b)
def main():
    r=json.loads(CUST.read_text());assert r['counts']=={'test':{'verified':100},'train':{'verified':702}}
    tr=sorted([v for v in r['results'] if 'train' in v['split_tags']],key=lambda v:hashlib.sha256(v['id'].encode()).hexdigest())[:88]
    te=sorted([v for v in r['results'] if 'test' in v['split_tags']],key=lambda v:v['id'])
    def make(v):
        p=Path('documents')/(v['id']+'.txt')
        s=json.loads((UP/(v['id']+'.json')).read_text())['content'].encode()
        assert hashlib.sha1(s).hexdigest()==v['expected_sha1']
        p.write_bytes(s);return p
    dev=[make(v) for v in tr];test=[make(v) for v in te];out={};allraw={};rng=np.random.default_rng(9472)
    for k in BUDGET:
        choices={1:[0,1,2,3,4],2:[2,8,32]}
        searches={m:{o:rate(run(k,m,o,dev)) for o in os} for m,os in choices.items()}
        chosen={m:min(v,key=v.get) for m,v in searches.items()}
        raw={mode:run(k,m,o,test) for mode,m,o in [('specific-only',0,0),('fixed-mix',1,chosen[1]),('count-gate',2,chosen[2])]}
        a=np.array([[[x['input'],x['coded']] for x in vals] for vals in raw.values()])
        changes=[]
        for _ in range(3000):
            z=a[:,rng.integers(0,100,100),:].sum(axis=1);s=8*z[:,1]/z[:,0]
            changes.append([s[2]-s[0],s[2]-s[1]])
        result=dict(chosen_fixed_quarters=chosen[1],chosen_gate_k=chosen[2],dev_rates=searches,
                    test_bpb={m:rate(v) for m,v in raw.items()},
                    replacements={m:sum(x['replacements'] for x in v) for m,v in raw.items()},
                    exact_roundtrips=sum(map(len,raw.values())),test_bytes=sum(x['input'] for x in raw['count-gate']),
                    gate_minus_specific_95=list(np.quantile(np.array(changes)[:,0],[.025,.975])),
                    gate_minus_fixed_95=list(np.quantile(np.array(changes)[:,1],[.025,.975])))
        out[k]=result;allraw[k]=raw;print(k,json.dumps(result),flush=True)
    Path('RESULTS.json').write_text(json.dumps(out,indent=2)+'\n');Path('PER_DOCUMENT.json').write_text(json.dumps(allraw,indent=2)+'\n')
if __name__=='__main__':main()
