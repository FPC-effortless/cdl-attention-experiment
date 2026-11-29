"""Within-roster identity decodability across disjoint pairs of digit assignments."""
from causal_fit import *
import itertools
@torch.inference_mode()
def run(ck):
    m=s.setup(9731,False).eval()
    if ck!='parent':m.load_state_dict(torch.load(ROOT/(ck+'.pt'),weights_only=True))
    out={}
    for label,ns in [('familiar',s.NAMES),('fresh',('Jay','Kim','Pam','Roy'))]:
        rows=[(f'Log:           {ns[a]}:{x}. Log:           {ns[b]}:{y}. ',a,b,x,y) for a,b in itertools.permutations(range(4),2) for x,y in itertools.product(range(4),repeat=2)]
        states=[]
        for j in range(0,len(rows),24):
            _,st=m(s.old.ids([r[0] for r in rows[j:j+24]]),carry=True)
            states.extend(st[0][0][1][:,8:].flatten(1).double().numpy())
        X=np.array(states);Y=np.array([r[1:3] for r in rows]);fold=np.array([(r[3]+r[4])%2 for r in rows])
        out[label]={}
        for key,ytrain in [('actual',Y),('shuffled',np.random.default_rng(2020).permutation(Y))]:
            pred=np.zeros_like(Y)
            for f in (0,1):
                tr=fold==f;A=X[tr]-X[tr].mean(0);B=X[~tr]-X[tr].mean(0);G=A.T@A
                P=np.linalg.solve(G+np.eye(len(G))*max(np.trace(G)/len(G)*.01,1e-12),A.T)
                pred[~tr]=np.column_stack([(B@P@np.eye(4)[ytrain[tr,j]]).argmax(1) for j in (0,1)])
            hits=pred==Y;out[label][key]=[int(hits[:,0].sum()),int(hits[:,1].sum()),int(hits.all(1).sum())]
    (ROOT/f'identity-{ck}.json').write_text(json.dumps(out))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,['parent','bridge-0-0','bridge-1-1']))
