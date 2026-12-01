"""Full-parameter backward/update qualification, not pretraining."""
import json,resource,time,torch
from model import fit,Model
from torch.nn import functional as F
from pathlib import Path
torch.manual_seed(17); torch.set_num_threads(2)
c,n=fit(170000000,1024,'liquid'); m=Model(c); opt=torch.optim.AdamW(m.parameters(),lr=3e-4,betas=(.9,.95),weight_decay=.1,foreach=False)
x=torch.randint(0,c.vocab,(1,16));y=torch.randint(0,c.vocab,(1,16));start=time.perf_counter()
loss=F.cross_entropy(m(x).flatten(0,1),y.flatten());loss.backward();norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);before=m.emb.weight[0,:16].detach().clone();opt.step();assert torch.isfinite(m.emb.weight).all() and not torch.equal(before,m.emb.weight[0,:16]);
r=dict(params=n,device='cpu',precision='fp32',batch=1,sequence=16,steps=1,loss=loss.item(),grad_norm=norm.item(),elapsed_seconds=time.perf_counter()-start,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,torch=str(torch.__version__),status='pass',scope='single full-parameter synthetic optimizer qualification only')
print(json.dumps(r,indent=2));Path('edge_qualification.json').write_text(json.dumps(r,indent=2)+'\n')
