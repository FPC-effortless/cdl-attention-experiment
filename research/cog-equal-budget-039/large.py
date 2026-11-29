"""Equal-exposure low-rate width-448 continuations from the original nine-pass checkpoints."""
from gqa import *
import inspect,textwrap,time
def build_large(arm,seed):
    folder=Path('/tmp/cog039')/f'{arm}-{seed}'
    ck=torch.load(folder/'checkpoint.pt',weights_only=True)
    m,_=old.build(448,arm,seed);m.load_state_dict(ck['weights'])
    if arm=='HH':
        torch.manual_seed(seed+37000)
        for l in m.parent.core.blocks:
            orig=type(l).forward
            src=textwrap.dedent(inspect.getsource(orig)).replace('32,8) if state','32,self.payload.out_features) if state').replace('s[:,:8],s[:,8:]','s[:,:8,:8],s[:,8:]').replace('msg=msg*(rd+w)+mb','msg=torch.nn.functional.pad(msg*(rd+w),(0,self.payload.out_features-8))+mb').replace('torch.cat((ns,nb),1)','torch.cat((torch.nn.functional.pad(ns,(0,self.payload.out_features-8)),nb),1)')
            env=dict(orig.__globals__);exec(src,env);l.__class__=type('Expanded',(type(l),),{'forward':env['forward']})
            l.payload=old.expand(l.payload,32,448);l.direct=old.expand(l.direct,448,32)
    opt=torch.optim.AdamW(m.parameters(),lr=.0005);opt.load_state_dict(ck['optimizer'])
    for p,st in opt.state.items():
        for k in ('exp_avg','exp_avg_sq'):
            v=st[k]
            if v.shape!=p.shape:
                pad=torch.zeros_like(p);pad[tuple(slice(0,i) for i in v.shape)]=v;st[k]=pad
    for group in opt.param_groups:group['lr']=.0005
    return m,opt
def run_large(job):
    arm,seed=job;torch.set_num_threads(1)
    m,opt=build_large(arm,seed);X=np.load(old.root/'trainx.npy',mmap_mode='r');Y=np.load(old.root/'trainy.npy',mmap_mode='r')
    ck=P/f'large-{arm}-{seed}.pt';history={}
    if ck.exists():
        d=torch.load(ck,weights_only=True);m.load_state_dict(d['weights']);opt.load_state_dict(d['optimizer']);history=d['history']
    dev=data.build(512,388140)
    for ep in range(10+len(history),19):
        start=time.monotonic();perm=np.random.default_rng(seed+77191+ep-1).permutation(len(X));clipped=0;loss=0.
        for j in range(0,len(X),128):
            rows=perm[j:j+128];m.train();opt.zero_grad(set_to_none=True)
            l=m.query_loss(torch.from_numpy(X[rows]),torch.from_numpy(Y[rows]));l.backward()
            clipped+=int(torch.nn.utils.clip_grad_norm_(m.parameters(),1.)>1.);opt.step();loss+=float(l.detach())*len(rows)
        history[str(ep)]=dict(epoch=ep,clipped=clipped,loss=loss/len(X),dev=old.eval_model(m,dev),seconds=time.monotonic()-start)
        tmp=ck.with_suffix('.tmp');torch.save(dict(weights=m.state_dict(),optimizer=opt.state_dict(),history=history),tmp);tmp.replace(ck)
        save(f'large-progress-{arm}-{seed}.json',history)
    scores={}
    for label,panel in [('fresh',data.build(3000,388181)),('audit',data.load('audit'))]:
        arrays,scores[label]=predict(m,panel);np.savez_compressed(P/f'large-pred-{arm}-{seed}-{label}.npz',**arrays)
    save(f'large-eval-{arm}-{seed}.json',scores)
if __name__=='__main__':
    with ProcessPoolExecutor(6) as ex:list(ex.map(run_large,[(arm,s) for arm in ('HH','GQA') for s in S]))
