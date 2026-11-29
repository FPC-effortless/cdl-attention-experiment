"""Post-hoc rescore on the previously opened audit. No model choice uses this panel."""
from scale037 import *
import time
def score(a):
    k,p,r=a;torch.set_num_threads(1);m,_=model(9517,k,p);f=P/f'epoch-{k}-{p}-{r}.pt'
    while not f.exists():time.sleep(2)
    for attempt in range(6):
        try:m.load_state_dict(torch.load(f,weights_only=True));break
        except (EOFError,RuntimeError):
            if attempt==5:raise
            time.sleep(1)
    return dict(arm=a,result=eval_model(m,data.load('audit')))
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:write('reused-audit.json',list(ex.map(score,[(24,8,.0005),(96,32,.0005),(24,8,.003)])))
