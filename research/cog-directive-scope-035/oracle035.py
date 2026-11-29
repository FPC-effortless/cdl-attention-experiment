"""Annotated sentence-type intervention and an independent write-key repeat audit."""
from scope035 import *
@lru_cache(maxsize=8000)
def assertion_spans(text,marker):
    # Oracle reference uses the known assertion format at evaluation.
    mask=np.zeros(len(text),bool)
    for h in re.finditer(r'(?:(?<=^)|(?<=\. ))'+re.escape(marker)+r':\s+[A-Za-z]+:[0-3]\.',text):
        mask[h.start():h.end()]=True
    return mask

class Oracle(Intervention):
    def __init__(self,seed):
        super().__init__(seed);self.l.sample_match.register_forward_hook(self.block)
    def block(self,mod,args,z):
        if not self.do_block:return z
        return z.masked_fill(self.oracle[...,None],-30)
    def __call__(self,x):
        self.oracle=torch.as_tensor(np.asarray([assertion_spans(bytes(row).decode('ascii'),self.marker) for row in x.tolist()]))
        return super().__call__(x)

@torch.inference_mode()
def audit(seed):
    torch.set_num_threads(1);model=Oracle(seed)
    records=read(HERE/'confirm.json');out={}
    for mk in ('Log','Desk','Local file','Daily memo','Memo','Note','New fact','Item'):
        model.marker=mk;ds=list(jobs(records,mk,'ordinary'));entry={}
        for lock in ('none','cue'):
            model.lock=lock;model.control='native';model.do_block=True
            entry[lock]=measure(model,ds,len(records))
        out[mk]=entry;store(f'oracle-{seed}.json',out)
    # Audit write-key nearest earlier digit, once per context (owner questions share a prefix).
    native=reg.delta;net=base(seed);stats={}
    for mk in ('Log','Desk','Local file','Daily memo'):
        rows=[change(make_rows(w,n,p,sr,'match','far')[j][0],mk) for w,n,p in records for sr in (0,1) for j in (0,4)]
        vals=[]
        for ix in range(0,len(rows),32):
            items=rows[ix:ix+32];at=torch.tensor([[i for i,c in enumerate(t) if c in '0123'] for t in items]);idx=torch.arange(len(items))[:,None]
            def trace(k,v,q,g,b):
                keys=k[idx,at];sim=keys@keys.transpose(1,2)
                vals.extend(torch.stack([sim[:,j,:j].amax(1) for j in range(1,5)],1).tolist());return native(k,v,q,g,b)
            try:reg.delta=trace;net(s.old.ids(items))
            finally:reg.delta=native
        stats[mk]=vals
    store(f'overlap-{seed}.json',stats)

if __name__=='__main__':
    import time
    while not (HERE/'confirm.json').exists():time.sleep(1)
    with ProcessPoolExecutor(3) as ex:list(ex.map(audit,SEEDS))
