"""At first availability, intervene only on the queried late owner's fact."""
from replay import *
@torch.inference_mode()
def run(seed):
    torch.set_num_threads(1);m=winner_model(seed,'prefix');ws,p=sealed();native=altlayer.delta
    groups=defaultdict(list)
    for wi,rec in enumerate(ws):
        for src in (0,1):
            for j,(text,y) in enumerate(make_rows(*rec,p['7-first'][wi],src,'match','far')):
                if j%4<2:continue
                logs=list(re.finditer(r'Log: +[A-Za-z]+:([0-3])\. ',text))
                last=logs[j%4];t=text[:last.end()]+text[text.index('What code for '):]
                groups[len(t)].append(((wi,src,j//4,j%4-2),t,y,last.start(1),logs[2].start()))
    out={}
    for mode in ('normal','gain','address','both','block_late_comparison'):
        flags=np.zeros((48,2,2,2),int)
        for rows in groups.values():
            for i in range(0,len(rows),64):
                chunk=rows[i:i+64];x=s.old.ids([r[1] for r in chunk]);ix=torch.arange(len(x));at=[r[3] for r in chunk]
                def change(k,v,q,g,state):
                    if mode in ('gain','both'):g=g.clone();g[ix,at]=1.
                    if mode in ('address','both'):k=k.clone();k[ix,at]=q[:,-1]
                    return native(k,v,q,g,state)
                h=None
                try:
                    altlayer.delta=change
                    if mode=='block_late_comparison':
                        def off(mod,args,z):
                            z=z.clone()
                            for n,row in enumerate(chunk):z[n,row[4]:]=-24
                            return z
                        h=m.parent.core.blocks[0].sample_match.register_forward_hook(off)
                    pred=m(x)[:,-1].argmax(-1).tolist()
                finally:
                    altlayer.delta=native
                    if h:h.remove()
                for (loc,t,y,_,_),v in zip(chunk,pred):flags[loc]=int(v==y)
        out[mode]=flags.tolist()
    (ROOT/f'acquisition-{seed}.json').write_text(json.dumps(out,separators=(',',':')))
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,SEEDS))
