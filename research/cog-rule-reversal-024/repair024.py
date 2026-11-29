"""Second stage: compare standard training, complete source-rule crossings, and a margin objective."""
from study import *
import time

def run(job):
    seed,kind,pos,lex,arm=job
    tag=f'{seed}-{kind}-{pos}-{lex}'
    m=restore(seed,'owner','ctx-{}-owner-2')
    m.load_state_dict(torch.load(ROOT/(tag+'.pt'),weights_only=True))
    opt=torch.optim.AdamW(m.parameters(),lr=.0003,betas=(.9,.95))
    episodes=list(stream(seed))[128:]
    for it,(w,ns,idx,src) in enumerate(episodes*2):
        m.train()
        pair=PAIRS[idx if lex=='multi' else 0]
        a=make_rows(w,ns,pair,src,kind,pos)
        if arm!='standard':
            b=make_rows(w,ns,pair,1-src,kind,pos)
            q=1+it%3
            rows=[group[j] for group in (a,b) for j in (0,q,4,4+q)]
        else: rows=a
        z,y=s.old.forward(m,rows)
        loss=F.cross_entropy(z,y)
        if arm=='margin':
            new,old=y[0],y[2]
            gap=(z[:,new]-z[:,old]).reshape(2,4)
            loss=loss+.25*F.softplus(2.-(gap[:,0]-gap[:,2])).mean()
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    out={}
    dev=panel(32,24901)
    for label,ps in [('names',PAIRS[:1]),('joint',HELD[:1])]:
        out[label]=evaluate(m,kind,pos,dev,ps,True)
    t=tag+'-'+arm
    torch.save(m.state_dict(),ROOT/(t+'.pt'))
    (ROOT/('second-'+t+'.json')).write_text(json.dumps(out,separators=(',',':')))

def confirm(job):
    seed,kind,pos,lex,arm=job;tag='-'.join(map(str,job))
    m=restore(seed,'owner','ctx-{}-owner-2')
    m.load_state_dict(torch.load(ROOT/(tag+'.pt'),weights_only=True));d=seal_panel()
    out={k:evaluate(m,kind,at,d,pairs,fresh,mask) for k,pairs,fresh,at,mask in
         [('familiar',PAIRS[:1],False,pos,False),('names',PAIRS[:1],True,pos,False),
          ('joint',HELD[1:],True,pos,False),('relocated',PAIRS[:1],True,'far' if pos=='near' else 'near',False),
          ('masked',PAIRS[:1],True,pos,True)]}
    (ROOT/('audit-'+tag+'.json')).write_text(json.dumps(out,separators=(',',':')))

if __name__=='__main__':
    torch.set_num_threads(1)
    while not (ROOT/'action-scores.json').exists():time.sleep(2)
    arm=winners()['match']
    jobs=[(seed,*arm,obj) for obj in ('standard','crossed','margin') for seed in SEEDS]
    with ProcessPoolExecutor(5) as ex:
        list(ex.map(run,jobs))
        list(ex.map(confirm,jobs))
