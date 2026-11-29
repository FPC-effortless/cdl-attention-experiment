"""Matched interventions on name order, value order, or query alone in two-record passages."""
from causal_fit import *
import itertools
@torch.inference_mode()
def run(ck):
    m=s.setup(9731,False).eval()
    if ck!='parent':m.load_state_dict(torch.load(ROOT/(ck+'.pt'),weights_only=True))
    out={}
    ns=('Jay','Kim','Pam','Roy')
    cases=[(a,b,x,y) for a,b in itertools.permutations(ns,2) for x,y in itertools.permutations(range(4),2)]
    for mode in ('name_order','value_order','question'):
        vals=[]
        for j in range(0,len(cases),12):
            arr=[];alt=[];qs=[];rhs=[];yy=[]
            for a,b,x,y in cases[j:j+12]:
                p=lambda a,b,x,y:f'Log:           {a}:{x}. Log:           {b}:{y}. '
                arr.append(p(a,b,x,y));alt.append(p(b,a,x,y) if mode=='name_order' else p(a,b,y,x) if mode=='value_order' else arr[-1])
                qs.append(f'What code for {a}?');rhs.append(f'What code for {b}?' if mode=='question' else qs[-1]);yy.append([48+x,48+y])
            _,st=m(s.old.ids(arr),carry=True);_,ds=m(s.old.ids(alt),carry=True)
            A=st[0][0][1][:,8:];B=ds[0][0][1][:,8:];q=s.old.ids(qs)
            z=m(q,state=st)[:,-1];zz=m(s.old.ids(rhs),state=ds)[:,-1]
            yy=torch.tensor(yy);idx=torch.arange(len(yy))
            margin=(zz[idx,yy[:,1]]-zz[idx,yy[:,0]])-(z[idx,yy[:,1]]-z[idx,yy[:,0]])
            vals.extend(torch.stack([(B-A).flatten(1).norm(dim=1),margin,(zz.argmax(1)!=z.argmax(1)).float()],1).tolist())
        out[mode]=np.mean(vals,axis=0).tolist()
    (ROOT/f'swap-{ck}.json').write_text(json.dumps(out))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(2) as ex:list(ex.map(run,['parent','bridge-1-1']))
