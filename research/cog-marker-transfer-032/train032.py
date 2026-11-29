from marker032 import *
ARMS=[''.join(map(str,a)) for a in itertools.product((0,1),repeat=3)]
TRAINMARK=('Log','Map','Book','Record','Entry','bare')
def fit(seed):
    torch.set_num_threads(1);records=panel();old={key(w) for w,n,p in records};names={x for w,n,p in records for x in n}
    tr=[(w,n) for w,n,*_ in training(seed+3200) if key(w) not in old and not names.intersection(n)][:96]
    dev={}
    for tag in ARMS:
        rand,full,pair=map(int,tag);m=model(seed);l=m.parent.core.blocks[0]
        if not full:
            m.requires_grad_(False)
            for mod in (l.address,l.write):mod.requires_grad_(True)
        params=[p for p in m.parameters() if p.requires_grad]
        opt=torch.optim.AdamW(params,lr=.00012 if full else .0003);rng=np.random.default_rng(seed+32171)
        for w,n in tr:
            p=words(rng,7,rng.choice(('first','middle','last')));src=int(rng.integers(2));mk=str(rng.choice(TRAINMARK));mk=mk if rand else 'Log'
            rows=make_rows(w,n,p,src,'match','far');Y=torch.tensor([y for t,y in rows]);X=[t for t,y in rows]
            z=m(s.old.ids([change(t,mk) for t in X]))[:,-1]
            loss=F.cross_entropy(z,Y)
            if pair:
                if mk!='Log':z2=m(s.old.ids(X))[:,-1]
                else:z2=z
                # Constrain the complete four-digit margin vector on semantically matched records.
                zd=z[:,48:52];ref=z2[:,48:52];loss=(loss+F.cross_entropy(z2,Y))*.5+.05*F.smooth_l1_loss(zd-zd.mean(1,keepdim=True),ref-ref.mean(1,keepdim=True))
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(params,1);opt.step()
        torch.save(m.state_dict(),ROOT/f'fit-{seed}-{tag}.pt')
        with torch.no_grad():dev[tag]={k:evaluate(m,records[:12],k) for k in ('Log','Ink','List')}
    dump(f'dev-{seed}.json',dev)
def select():
    ds=[json.loads((ROOT/f'dev-{s}.json').read_text()) for s in SEEDS]
    scores={}
    for t in ARMS:
        v=np.array([[d[t][k] for k in ('Log','Ink','List')] for d in ds]).sum((0,2))
        scores[t]=[int(v[:,2].min()),int(v[:,2].sum()),int(v[:,1].min())]
    return max(scores,key=scores.get),scores
@torch.inference_mode()
def test(job):
    seed,win=job;records=panel()[12:];res={}
    for tag in dict.fromkeys(['parent',win,'010','100','110']):
        m=model(seed)
        if tag!='parent':m.load_state_dict(torch.load(ROOT/f'fit-{seed}-{tag}.pt',weights_only=True))
        res[tag]={mk:evaluate(m,records,mk) for mk in ('Log','Tag','Note','Cue','Memo','bare')}
    dump(f'test-{seed}.json',res)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:
        list(ex.map(fit,SEEDS));win,scores=select();dump('choice.json',dict(best=win,scores=scores));list(ex.map(test,[(s,win) for s in SEEDS]))
