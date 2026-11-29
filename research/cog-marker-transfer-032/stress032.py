from dual032 import *
import marker032 as core
import time
@torch.inference_mode()
def run(seed):
    torch.set_num_threads(1);out={};data=fresh()
    assert len(data)==48
    mode,t=json.loads((ROOT/'dual-choice.json').read_text())['best'].split('-')
    for label in ('parent','dual'):
        m=model(seed);h=[] if label=='parent' else install(m,torch.load(ROOT/f'dual-{seed}.pt',weights_only=True),float(t),mode)
        d={}
        try:
            for n,tag in [(7,'New fact'),(7,'Fact'),(4,'Note'),(9,'Note')]:
                rng=np.random.default_rng(32971+n);ds=data if n==7 else [(w,ns,words(rng,n,'first')) for w,ns,p in data]
                d[f'{n}-{tag}']=evaluate(m,ds,tag)
            w,ns,p=data[0];t0=change(make_rows(w,ns,p,0,'match','far')[0][0],'Note');x=s.old.ids([t0]);z=m(x);err=[]
            for cut in (8,16,46,75):
                _,st=m(x[:,:cut],carry=True);err.append((m(x[:,cut:],state=st)-z[:,cut:]).abs().max().item())
            assert max(err)<.002
            d['chunk_error']=max(err)
        finally:
            for g in h:g.remove()
        out[label]=d
    dump(f'stress-{seed}.json',out)
if __name__=='__main__':
    while not (ROOT/'dual-choice.json').exists():time.sleep(1)
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,SEEDS))
