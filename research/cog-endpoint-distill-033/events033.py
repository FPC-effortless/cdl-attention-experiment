from fit033 import *
from marker032 import panel
@torch.inference_mode()
def run(seed):
    torch.set_num_threads(1);m=model(seed);l=m.parent.core.blocks[0];out={}
    for tag in ('Log','Note'):
        counts={}
        for w,n,p in panel():
            for src in (0,1):
                t=change(make_rows(w,n,p,src,'match','far')[0][0],tag)
                h=[];hook=l.load_key.register_forward_hook(lambda mod,args,z:h.append(z))
                try:m(s.old.ids([t]))
                finally:hook.remove()
                for r in re.finditer(r'[A-Za-z]+[^A-Za-z]',t):
                    e=r.end()-1;word=r.group()[:-1];role=word if word in ('Rule',tag,'What','code','for') else 'source' if word in p else 'owner'
                    k=(role,t[e]);v=counts.setdefault(str(k),[0,0]);v[0]+=int(h[0][0,e,0]>0);v[1]+=1
        out[tag]=counts
    dump(f'events-{seed}.json',out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,SEEDS))
