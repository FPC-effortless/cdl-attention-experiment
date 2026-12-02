"""Parameter accounting only. Estimates checked against instantiated COG modules."""
from pathlib import Path
import sys,inspect,textwrap,math,json
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cog040_lr_bridge'))
from scaled_models import load_source,count
from architecture import expand
V=50257
# Publisher TinyStories-1M tied token embeddings + learned positions + 8 GPT-Neo blocks.
# HF GPT-Neo has bias-free Q/K/V; post-attention and the two MLP transforms have biases.
D=64
NEO=V*D+2048*D+8*(12*D*D+10*D)+2*D
def m(d,ff,depth):
    source=load_source(d);a=source.NativeLM('HH',ff=(ff,)*depth)
    a.kinds='H'*depth
    if depth>2:
        a.core=source.Core(a.kinds,(ff,)*depth)
        a.payload_map=nn.ModuleList([nn.Linear(8,8) for _ in range(depth)])
        a.payload_probe=nn.ModuleList([nn.Linear(8,8) for _ in range(depth)])
        with torch.no_grad():
            for layer in list(a.payload_map)+list(a.payload_probe):
                nn.init.eye_(layer.weight);nn.init.zeros_(layer.bias)
    a.core.emb=nn.Embedding(V,d)
    for layer in a.core.blocks:
        o=type(layer).forward
        z=textwrap.dedent(inspect.getsource(o)).replace('32,8) if state','32,self.payload.out_features) if state').replace('s[:,:8],s[:,8:]','s[:,:8,:8],s[:,8:]').replace('msg=msg*(rd+w)+mb','msg=torch.nn.functional.pad(msg*(rd+w),(0,self.payload.out_features-8))+mb').replace('torch.cat((ns,nb),1)','torch.cat((torch.nn.functional.pad(ns,(0,self.payload.out_features-8)),nb),1)')
        ns=dict(o.__globals__);exec(z,ns)
        layer.__class__=type('Expanded',(type(layer),),{'forward':ns['forward']})
        layer.payload=expand(layer.payload,32,d);layer.direct=expand(layer.direct,d,32)
    return a
out = []
torch.set_num_threads(1)
for depth in (2,4,8):
    base=count(m(D,1,depth))
    ff=1+round((NEO-base)/((2*D+1)*depth))
    model=m(D,ff,depth).eval();p=count(model)
    assert p==base+(2*D+1)*depth*(ff-1)
    assert abs(p-NEO)<((2*D+1)*depth)
    with torch.inference_mode():
        x=torch.tensor([[50256,49331,40662,4096,50255,12,14,24,50256,11,62]])
        ref,full=model(x,carry=True)
        a,s=model(x[:,:5],carry=True);b,st=model(x[:,5:],state=s,carry=True)
        z=torch.cat((a,b),1);err=float((z-ref).abs().max())
        assert list(ref.shape)==[1,x.shape[-1],V] and err<2e-4
    out.append(dict(depth=depth,ff=ff,vocab=V,width=D,total=p,non_token_emb=p-V*D,delta=p-NEO,streaming_max_logit_abs_diff=err))
print(json.dumps(dict(tiny_stories_gpt_neo_calculated_parameters=NEO,gpt_neo_non_token_emb=NEO-V*D,
                      de_novo_width_scaled_COG040_family_only=True,training_updates=0,candidates=out),indent=2))
