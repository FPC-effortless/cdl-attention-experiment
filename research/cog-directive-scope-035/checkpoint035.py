"""Single-package learned COG-035 with 30 bytes of additional controller history."""
from learned035 import Controller,Learned
from scope035 import *
import io,postlayer
from torch import nn
from checkpoint033 import load_checkpoint
class StreamingModel(nn.Module):
    def __init__(self,parent,controller):
        super().__init__();self.parent=parent;self.controller=controller
        self.layer=parent.m.parent.core.blocks[0];self.layer.__class__=postlayer.RegisterAwareLayer
    def forward(self,x,state=None,carry=False):
        window=x if state is None else torch.cat((state[1],x),dim=1)
        load,ordinary=self.controller(window)[:,-x.shape[1]:].sigmoid().unbind(-1)
        self.layer.scope_mask=load>.5;self.layer.ordinary_probability=ordinary
        out=self.parent(x,None if state is None else state[0],carry)
        return (out[0],(out[1],window[:,-30:].clone())) if carry else out
def rebuild(path,variant='soft'):
    pkg=torch.load(path,weights_only=True,map_location='cpu');buf=io.BytesIO();torch.save(pkg['base'],buf);buf.seek(0)
    c=Controller();c.load_state_dict(pkg['controller']);m=StreamingModel(load_checkpoint(buf),c).eval()
    if variant=='selective':m.layer.operating=pkg['operating']
    elif variant!='soft':raise ValueError(variant)
    return m
@torch.inference_mode()
def verify():
    import time
    torch.set_num_threads(1);out={}
    for seed in SEEDS:
        while not (HERE/f'controller-{seed}.pt').is_file():time.sleep(2)
        while not (HERE/'select-choice.json').is_file():time.sleep(2)
        pkg={'operating':read(HERE/'select-choice.json')['best'],'base':torch.load(ROOT.parent/'cog-endpoint-distill-033'/f'COG033-{seed}.pt',weights_only=True),'controller':torch.load(HERE/f'controller-{seed}.pt',weights_only=True)}
        f=HERE/f'COG035-{seed}.pt';torch.save(pkg,f);m=rebuild(f);c=Controller();c.load_state_dict(pkg['controller']);original=Learned(seed,c.eval())
        errs=[]
        from selective035 import Selective
        for tag in ('soft','selective'):
            m=rebuild(f,tag)
            if tag=='selective':
                original=Selective(seed,c.eval());original.operating=pkg['operating']
            for w,n,p in read(HERE/'confirm.json')[:2]:
                for mk in ('Log','Desk','Local file','Daily memo'):
                    t=change(make_rows(w,n,p,0,'match','far')[0][0],mk);x=s.old.ids([t]);z=m(x);errs.append((z-original(x)).abs().max().item())
                    for cuts in ((1,13,31,55),(7,28,56,90)):
                        st=None;logits=[]
                        for part in torch.tensor_split(x,cuts,dim=1):
                            zz,st=m(part,st,True);logits.append(zz)
                        errs.append((z-torch.cat(logits,dim=1)).abs().max().item())
        assert max(errs)<.002,(seed,max(errs));out[seed]=dict(max_logit_error=max(errs),controller_parameters=sum(p.numel() for p in c.parameters()))
    store('verification.json',out)
if __name__=='__main__':verify()
