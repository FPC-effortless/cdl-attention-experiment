"""Linear availability of the two independently assigned values before the question."""
from causal_fit import *
import itertools
@torch.inference_mode()
def run(job):
    seed,ck=job;m=s.setup(seed,False).eval()
    if ck!='parent':m.load_state_dict(torch.load(ROOT/(ck+'.pt'),weights_only=True))
    def panel(names):
        rows=[(f'Log:           {a}:{x}. Log:           {b}:{y}. ',x,y) for a,b in itertools.permutations(names,2) for x,y in itertools.product(range(4),repeat=2)]
        states=[]
        for j in range(0,len(rows),24):
            x=s.old.ids([t for t,_,_ in rows[j:j+24]]);_,st=m(x,carry=True)
            states.extend(st[0][0][1][:,8:].flatten(1).double().numpy())
        return np.array(states),np.array([r[1:] for r in rows])
    A,Y=panel(s.NAMES);X,Z=panel(('Jay','Kim','Pam','Roy'))
    mean=A.mean(0);A-=mean;X-=mean
    G=A.T@A;P=np.linalg.solve(G+np.eye(len(G))*max(1e-12,np.trace(G)/len(G)*.01),A.T)
    counts={}
    for label,target in [('actual',Y),('shuffled',np.random.default_rng(20).permutation(Y))]:
        pred=np.column_stack([(X@P@np.eye(4)[target[:,j]]).argmax(1) for j in (0,1)])
        hits=pred==Z;counts[label]=[int(hits[:,0].sum()),int(hits[:,1].sum()),int(hits.all(1).sum())]
    (ROOT/f'stored-{seed}-{ck}.json').write_text(json.dumps(counts))
if __name__=='__main__':
    torch.set_num_threads(1)
    jobs=[(s0,'parent') for s0 in s.SEEDS]+[(9731,'bridge-1-1'),(9731,'bridge-0-0')]
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,jobs))
