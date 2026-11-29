from held028 import *
@torch.inference_mode()
def test(seed):
    m=load(seed,'c11');l=m.parent.core.blocks[0];records,pairs,long=cases();out={}
    for mode in ('normal','mute','invert'):
        scale=l.conf_scale.detach().clone()
        # Sign flip the scalar latch's output without changing stored match timing.
        import delayed
        original=delayed.scan
        def altered(z,a,state=None):
            seq,last=original(z,a,state)
            if z.size(-1)==1:
                altered.n+=1
                if altered.n==2:return (-seq,last)
            return seq,last
        saved=None
        if mode=='mute':l.conf_scale.fill_(-100)
        if mode=='invert':delayed.scan=altered
        try:
            flags=[]
            for j in range(0,len(records),4):
                rows=[]
                for i,(w,ns) in enumerate(records[j:j+4],j):
                    for src in (0,1):rows.extend(make_rows(w,ns,pairs[i],src,'match','far'))
                altered.n=0
                z,y=s.old.forward(m,rows);flags.extend((z.argmax(1)==y).reshape(-1,2,2,4).int().tolist())
            out[mode]=flags
        finally:l.conf_scale.copy_(scale);delayed.scan=original
    assert out['normal']==json.loads((ROOT/f'held-{seed}-c11.json').read_text())['short_far']
    (ROOT/f'ablate-{seed}.json').write_text(json.dumps(out,separators=(',',':')))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as ex:list(ex.map(test,SEEDS))
