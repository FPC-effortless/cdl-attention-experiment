"""Vary queried identity with the passage fixed and balance first versus last value."""
from causal_fit import *
import itertools,time
@torch.inference_mode()
def run(tag):
    m=s.setup(9731,False).eval()
    if tag!='parent':
        while not (ROOT/(tag+'.pt')).exists():time.sleep(2)
        time.sleep(1)
        m.load_state_dict(torch.load(ROOT/(tag+'.pt'),weights_only=True))
    out={}
    for label,names in [('familiar',s.NAMES),('held',s.DEV_NAMES),('fresh',('Jay','Kim','Pam','Roy'))]:
        rows=[];values=[]
        for a,b in itertools.permutations(names,2):
            for x,y in itertools.permutations(range(4),2):
                for who,d in [(a,x),(b,y)]:
                    rows.append((f'Log:           {a}:{x}. Log:           {b}:{y}. What code for {who}?',48+d))
                    values.append((48+x,48+y))
        pred=[]
        for j in range(0,len(rows),32):
            z,y=s.old.forward(m,rows[j:j+32]);pred+=z.argmax(1).tolist()
        pr=np.array(pred).reshape(-1,2);v=np.array(values)[::2];correct=pr==v
        out[label]=dict(passages=len(pr),first=int(correct[:,0].sum()),last=int(correct[:,1].sum()),both=int(correct.all(1).sum()),
            prediction_switch=int((pr[:,0]!=pr[:,1]).sum()),always_last=int((pr==v[:,1,None]).all(1).sum()),always_first=int((pr==v[:,0,None]).all(1).sum()))
    (ROOT/f'query-{tag}.json').write_text(json.dumps(out))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,['parent']+[f'bridge-{b}-{r}' for b in (0,1) for r in (0,1)]))
