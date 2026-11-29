"""Test whether an owner's information causally passes through the native bank."""
from owners import *
@torch.inference_mode()
def run(job):
    seed,tag=job;m=start(seed).eval()
    if tag!='parent':m.load_state_dict(torch.load(ROOT/(tag+'.pt'),weights_only=True))
    out={};rng=np.random.default_rng(21617)
    pairs=[(*roster(rng,True),*rng.choice(4,2,replace=False)) for _ in range(240)]
    for j in range(0,len(pairs),12):
        rows=sum([quartet(*a) for a in pairs[j:j+12]],[])
        x=s.old.ids([t for t,_ in rows]);y=torch.tensor([v for _,v in rows]);cut=rows[0][0].index('What code')
        _,st=m(x[:,:cut],carry=True)
        alt=torch.arange(len(x)).reshape(-1,4)[:,[2,3,0,1]].flatten()
        hh,mat=st[0][0];B=mat[:,8:];ss=x[:,cut:];idx=torch.arange(len(x))
        z=m(ss,state=st)[:,-1];base=z[idx,y[alt]]-z[idx,y]
        for mode in ('native','donor_bg','zero_bg','other_paths','whole_donor'):
            donor=mode in ('other_paths','whole_donor')
            ls=[tuple(v[alt] for v in layer) for layer in st[0]] if donor else list(st[0])
            h,b=ls[0];bank=B[alt] if mode in ('donor_bg','whole_donor') else B*0 if mode=='zero_bg' else B
            ls[0]=h,torch.cat((b[:,:8],bank),1)
            def exchange(v):
                if torch.is_tensor(v):return v[alt]
                if isinstance(v,(tuple,list)):return type(v)(exchange(a) for a in v)
                return v
            rest=exchange(st[1:]) if donor else st[1:]
            assert torch.equal(st[1],st[1][alt])
            zz=m(ss,state=(ls,*rest))[:,-1];pred=zz.argmax(1)
            delta=zz[idx,y[alt]]-zz[idx,y]-base
            out.setdefault(mode,[]).extend(torch.stack([(pred==y).reshape(-1,4).all(1),(pred==y[alt]).reshape(-1,4).all(1),delta.reshape(-1,4).mean(1)],1).tolist())
            if mode=='whole_donor':assert (zz-z[alt]).abs().max()<.002
    (ROOT/f'transplant-{seed}-{tag}.json').write_text(json.dumps(out,separators=(',',':')))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,[(seed,t.format(seed)) for t in sys.argv[1:] for seed in s.SEEDS]))
