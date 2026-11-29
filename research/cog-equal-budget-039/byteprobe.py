"""Oracle query-direction and read-amplitude sensitivity in the frozen COG-035 model."""
import sys
from pathlib import Path
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'cog-target-write-038'))
from bridge import *
DEST=Path(__file__).resolve().parent
@torch.inference_mode()
def run(seed):
    torch.set_num_threads(1);m=build(seed,35,8)
    envs=[type(l).forward.__globals__ for l in m.parent.m.parent.core.blocks]
    funcs=[e['delta'] for e in envs];out={}
    for marker in ('Log','Desk','Local file','Daily memo','Weather report'):
        records=[]
        for x,fields in jobs(read(PRE/'fresh.json'),marker,'ordinary'):
            wi,sr,r,ow,im,y=fields;ix=im==0
            if not ix.any():continue
            x=x[ix];ow=ow[ix];y=y[ix];cache=[]
            def record(fn):
                def f(k,v,q,g,b):
                    msg,end=fn(k,v,q,g,b);cache.append((k,v,q,g,b,msg));return msg,end
                return f
            try:
                for e,fn in zip(envs,funcs):e['delta']=record(fn)
                base=m(x)[:,-1].argmax(-1)
            finally:
                for e,fn in zip(envs,funcs):e['delta']=fn
            digits=((x>=48)&(x<=51)).nonzero().reshape(len(x),5,2)[:,:,1]
            # Prefix contains original owners 0,1, revision owner 0, then 2,3.
            import re
            positions=[]
            for row in x.tolist():
                text=bytes(row).decode('ascii')
                name=text.split('What code for ')[1].rstrip('?')
                hit=re.search(r'\b'+re.escape(name)+r':([0-3])',text)
                assert hit is not None
                positions.append(hit.start(1))
            pos=torch.tensor(positions)
            predictions=[base.numpy()]
            for layer in (0,1):
                for mode in ('target_key','negative_key','zero_read','double_read'):
                    def intervene(k,v,q,g,b):
                        if mode in ('target_key','negative_key'):
                            q=q.clone();q[:,-1]=cache[layer][0][torch.arange(len(x)),pos]*(1 if mode=='target_key' else -1)
                        msg,end=funcs[layer](k,v,q,g,b)
                        if mode in ('zero_read','double_read'):
                            msg=msg.clone();msg[:,-1]*=0 if mode=='zero_read' else 2
                        return msg,end
                    try:envs[layer]['delta']=intervene;z=m(x)[:,-1].argmax(-1)
                    finally:envs[layer]['delta']=funcs[layer]
                    predictions.append(z.numpy())
            for j in range(len(x)):records.append([int(y[j])]+[int(a[j]) for a in predictions])
        out[marker]=records
    (DEST/f'byteprobe-{seed}.json').write_text(json.dumps(out))
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,SEEDS))
