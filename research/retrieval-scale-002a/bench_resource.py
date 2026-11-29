import torch,sys,time,json,resource
from scaled_models import build,count
from data import build as gen
from torch.nn.utils import clip_grad_norm_
torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
w=int(sys.argv[1]);arm=sys.argv[2];b=128
m,_=build(w,arm,9403);o=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.1)
x,y,q=gen(b,843828734);x=torch.from_numpy(x);y=torch.from_numpy(y)
a=[]
for j in range(3):
 t=time.monotonic();o.zero_grad(set_to_none=True);l=m.query_loss(x,y);l.backward();g=clip_grad_norm_(m.parameters(),1.);assert torch.isfinite(g) and torch.isfinite(l);o.step();a.append(time.monotonic()-t)
print(json.dumps(dict(width=w,arm=arm,batch=b,parameters=count(m),times=a,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)),flush=True)
