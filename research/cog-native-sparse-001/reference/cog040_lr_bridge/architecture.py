"""Equal-exposure low-rate width-448 continuations from the original nine-pass checkpoints."""
import torch,numpy as np,json,sys,os
from pathlib import Path
from torch.nn import functional as F
import scaled_models,data
from types import SimpleNamespace
def expand(old,nout,nin):
    new=torch.nn.Linear(nin,nout,bias=old.bias is not None)
    with torch.no_grad():
        new.weight.mul_(.05);new.weight[:old.out_features,:old.in_features].copy_(old.weight)
        if old.bias is not None:new.bias.zero_();new.bias[:old.out_features].copy_(old.bias)
        if nin>old.in_features:new.weight[:,old.in_features:].zero_()
    return new
old=SimpleNamespace(build=scaled_models.build,expand=expand)
import inspect,textwrap,time
def build_large(arm,seed):
    folder=Path(os.environ['COG_INPUT'])/'checkpoints'/f'{arm}-{seed}'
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
