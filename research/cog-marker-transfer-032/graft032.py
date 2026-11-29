"""Exchange one state component after the first two assertions in matched Log and Note runs."""
from marker032 import *
@torch.inference_mode()
def run(seed):
    torch.set_num_threads(1);m=model(seed);out={};data=panel()
    arms=('clean','bad','first_bank','matrix','source_register','rest_first','second_layer','both_layers','all')
    flags={k:np.zeros((len(data),2,2,4),bool) for k in arms}
    for j in range(0,len(data),4):
        rows=[]
        for w,n,p in data[j:j+4]:
            for src in (0,1):
                for text,y in make_rows(w,n,p,src,'match','far'):
                    cut=text.index(p[src]+':');rows.append((text[:cut],text[cut:],y))
        clean=s.old.ids([a for a,b,y in rows]);bad=s.old.ids([a.replace('Log:','Note:') for a,b,y in rows]);query=s.old.ids([b for a,b,y in rows]);y=torch.tensor([y for a,b,y in rows])
        _,c=m(clean,carry=True);_,d=m(bad,carry=True)
        for arm in arms:
            if arm in ('clean','all'):state=c
            elif arm=='bad':state=d
            else:
                states=list(d[0]);layer=list(states[0])
                if arm=='matrix':layer[1]=torch.cat((layer[1][:,:8],c[0][0][1][:,8:]),1)
                if arm=='first_bank':layer[1]=c[0][0][1]
                if arm=='source_register':layer[2]=c[0][0][2]
                if arm=='rest_first':layer=[v if i in (1,2) else c[0][0][i] for i,v in enumerate(layer)]
                states[0]=tuple(layer)
                if arm=='second_layer':states[1]=c[0][1]
                if arm=='both_layers':states=c[0]
                state=(states,*d[1:])
            pred=m(query,state=state)[:,-1].argmax(-1)
            flags[arm][j:j+4]=(pred==y).reshape(-1,2,2,4).numpy()
    for k,v in flags.items():out[k]=[int(v[...,0].all(2).sum()),int(v.all((1,2,3)).sum())]
    dump(f'graft-{seed}.json',out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,SEEDS))
