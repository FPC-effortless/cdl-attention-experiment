from train028 import *
import time,math
def moremodel(seed,arm):
    m=prepare(seed,'201')
    m.load_state_dict(torch.load(ROOT/f'{seed}-201.pt',weights_only=True));l=m.parent.core.blocks[0]
    if arm[0]=='1':
        l.signed=True
        l.conf_scale=torch.nn.Parameter(torch.tensor(math.log(8.)))
        l.conf_threshold=torch.nn.Parameter(torch.tensor(math.atanh(.7)))
        def punctuation(mod,args):
            x=args[0];l.clause_end=(x==46)|(x==33)|(x==63)|(x==10)
        m.parent.local.register_forward_pre_hook(punctuation)
    return m
def more(job):
    seed,arm=job;m=moremodel(seed,arm);l=m.parent.core.blocks[0];opt=optimizer(m);l.capture_gain=arm[1]=='1'
    for w,ns,p,u,v,q in training(seed+2800)[192:448]:
        pair=p if u<.75 else ('File','Tale');pos='far' if v<.5 else 'near'
        rows=[group[j] for src in (0,1) for group in [make_rows(w,ns,pair,src,'match',pos)] for j in (0,q,4,4+q)]
        m.train();z,y=s.old.forward(m,rows);gap=(z[:,y[0]]-z[:,y[2]]).reshape(2,4)
        loss=F.cross_entropy(z,y)+.25*F.softplus(2.-(gap[:,0]-gap[:,2])).mean()
        if arm[1]=='1':
            ix=[t.index(':',t.index(pair[i//4]+':')+5)+1 for i,(t,_) in enumerate(rows)]
            gain=l.logit_trace[torch.arange(8),ix].reshape(2,4)
            loss=loss+.25*(F.softplus(2.-gain[:,0])+F.softplus(2.+gain[:,2])).mean()
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    l.capture_gain=False;tag='c'+arm
    torch.save(m.state_dict(),ROOT/f'{seed}-{tag}.pt')
    (ROOT/f'dev-{seed}-{tag}.json').write_text(json.dumps(measure(m,panels()[0],DEV),separators=(',',':')))
if __name__=='__main__':
    torch.set_num_threads(1)
    while not all((ROOT/f'dev-{s}-201.json').exists() for s in SEEDS):time.sleep(2)
    with ProcessPoolExecutor(3) as ex:list(ex.map(more,[(s,a+b) for a,b in itertools.product('01',repeat=2) for s in SEEDS]))
