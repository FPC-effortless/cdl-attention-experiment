"""Measure native downstream sensitivity at three adjacent points on the bank read path."""
from causal_fit import *
def run(job):
    seed,tag=job;m=s.setup(seed,False).eval()
    if tag!='parent':m.load_state_dict(torch.load(ROOT/f'{seed}-{tag}.pt',weights_only=True))
    m.requires_grad_(False);l=m.parent.core.blocks[0];taps={}
    hooks=[l.combine.register_forward_hook(lambda mod,args,out:taps.update(gate=out.sigmoid())),
           l.direct.register_forward_hook(lambda mod,args,out:taps.update(message=args[0],direct=out)),
           l.out.register_forward_pre_hook(lambda mod,args:taps.update(mixed=args[0]))]
    _,(_,ws)=s.old.split(seed)
    cases=[(w,f) for w in ws for f in range(4) if s.old.parity(w,f)==1]
    out=[]
    for j in range(0,len(cases),8):
        rows=sum([examples(w,f,s.NAMES,s.FAMILIES[f],2,7000+j+k) for k,(w,f) in enumerate(cases[j:j+8])],[])
        x=s.old.ids([t for t,_ in rows]);y=torch.tensor([v for _,v in rows]);cut=rows[0][0].index('What code')
        other=torch.arange(len(x)).reshape(-1,2,4).flip(1).flatten();mask=(y!=y[other])&(torch.arange(len(x))%8<4)
        with torch.no_grad():_,st=m(x[:,:cut],carry=True)
        ls=list(st[0]);h,bank=ls[0];B=bank[:,8:].detach().requires_grad_();D=B.detach()[other]-B.detach()
        ls[0]=h,torch.cat((bank[:,:8],B),1)
        z=m(x[:,cut:],state=(ls,*st[1:]))[:,-1];idx=torch.arange(len(z))
        margin=z[idx,y[other]]-z[idx,y]
        grad=torch.autograd.grad(margin.sum(),[B,taps['message'],taps['direct'],taps['mixed']])
        outrow=[D.flatten(1).norm(dim=1)]+[g.flatten(1).norm(dim=1) for g in grad]+[taps['gate'].mean((1,2))]
        with torch.no_grad():
            ls[0]=h,torch.cat((bank[:,:8],B[other]),1)
            alt=m(x[:,cut:],state=(ls,*st[1:]))[:,-1];diff=(alt[idx,y[other]]-alt[idx,y])-margin
            outrow += [diff,(alt.argmax(1)==y[other]).float(),(z.argmax(1)==y).float()]
        out.extend(torch.stack(outrow,1)[mask].detach().tolist())
    for hook in hooks:hook.remove()
    (ROOT/f'trace-{seed}-{tag}.json').write_text(json.dumps(dict(n=len(out),mean=np.mean(out,0).tolist(),median=np.median(out,0).tolist())))
if __name__=='__main__':
    torch.set_num_threads(1)
    tags=sys.argv[1:] or ['parent']
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,[(seed,t) for seed in s.SEEDS for t in tags]))
