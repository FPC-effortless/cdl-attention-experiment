"""Unrestricted prose QA after matched narrow and wide continuations."""
from backbone import *
from prose import ids,score
from time import sleep
@torch.inference_mode()
def worker(job):
    seed,ch,addr=job;torch.set_num_threads(1);f=P/f'back-{seed}-{ch}-{addr}.pt'
    while not f.with_suffix('.json').exists():sleep(2)
    m=build(seed,ch,addr);m.load_state_dict(torch.load(f,weights_only=True));records=[]
    for r in read(P/'devpanel.json'):
        st=None
        for x in ids(r['context']+'\nQuestion: '+r['question']+'\nAnswer: ').split(192,1):z,st=m(x,state=st,carry=True)
        ans=[]
        for j in range(32):
            token=int(z[0,-1].argmax())
            if token in (0,10,13):break
            ans.append(token);z,st=m(torch.tensor([[token]]),state=st,carry=True)
        phrase=''.join(chr(x) if x<128 else '\ufffd' for x in ans) if any(x>255 for x in ans) else bytes(ans).decode(errors='replace')
        scores=[score(phrase,y) for y in r['answers']]
        records.append(dict(id=r['id'],prediction=phrase,em=max(a for a,b in scores),f1=max(b for a,b in scores)))
    put(f'wideqa-{seed}-{ch}-{addr}.json',records)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:
        for ch,addr in [(128,24),(384,96)]:list(ex.map(worker,[(s,ch,addr) for s in SEEDS]))
