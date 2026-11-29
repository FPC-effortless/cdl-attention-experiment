"""Input-conditioned signed write correction; no delimiter or oracle owner inputs."""
from scale037 import *
def fit(seed):
    torch.set_num_threads(1);m,opt=model(seed,24,8);buf=[];mult=[1.]
    def incoming(mod,args):
        x,emb=args[:2];prev=args[2]
        last=torch.zeros_like(x[:,:1]) if prev is None else prev[:,-1:]
        buf[:]=[torch.cat((emb(x),emb(torch.cat((last,x[:,:-1]),1))),-1)]
    m.parent.local.register_forward_pre_hook(incoming)
    for l in m.parent.core.blocks:
        l.correction=nn.Linear(192,1);nn.init.zeros_(l.correction.weight);nn.init.zeros_(l.correction.bias)
        l.write.register_forward_hook(lambda mod,args,z,l=l:z+mult[0]*l.correction(buf[0]))
        opt.add_param_group({'params':l.correction.parameters()})
    for g in opt.param_groups:g['lr']=.0005
    tr=np.load(P/'train.npz');x,y=tr['x'],tr['y'];rng=np.random.default_rng(seed+37001);ds=np.load(P/'hold.npz');panel=tuple(ds[n] for n in ('x','y','q'))
    out={'pre':eval_model(m,panel)}
    for i in range(128):
        ix=rng.choice(4096,32,replace=False);opt.zero_grad(set_to_none=True);m.train();l=m.query_loss(torch.from_numpy(x[ix]),torch.from_numpy(y[ix]));l.backward();nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
    for a in (1.,0.,-1.):mult[0]=a;out[str(a)]=eval_model(m,panel)
    write(f'context-{seed}.json',out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:list(ex.map(fit,S))
