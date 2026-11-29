import argparse,hashlib,itertools,json,time,inspect,textwrap
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
from model import NativeLM,CogLayer,hard,count,D,scan,delta
P=Path(__file__).resolve().parent
SHA=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
# COG-022 formula port: change only first-layer background write projections.
src=textwrap.dedent(inspect.getsource(CogLayer.forward))
old='k=F.normalize(self.address(u)[...,8:],dim=-1);q=F.normalize(self.readaddr(u)[...,8:],dim=-1);vbg=self.payload(u).tanh();gb=self.write(u).squeeze(-1).sigmoid().square()*rp[...,0]'
new='write_input=u+self.alpha*r if self.alpha else u;k=F.normalize(self.address(write_input)[...,8:],dim=-1);q=F.normalize(self.readaddr(u)[...,8:],dim=-1);vbg=self.payload(write_input).tanh();gb=self.write(write_input).squeeze(-1).sigmoid().square()*rp[...,0]'
assert src.count(old)==1
exec(src.replace(old,new),globals())
class ContextWrite(CogLayer):
    forward=forward

def make(kind,alpha):
    p=P/f'parent-{kind}.safetensors';rec=json.loads((P/f'parent-{kind}.json').read_text());assert SHA(p)==rec['sha256'];m=NativeLM(kind);m.load_state_dict(load_file(str(p)),strict=True);assert count(m)==rec['parameters'];m.core.blocks[0].__class__=ContextWrite;m.core.blocks[0].alpha=alpha;return m

class Thinking(nn.Module):
    def __init__(self,m):super().__init__();self.m=m
    def forward(self,x,steps=(0,4)):
        z,s,h=self.m(x,carry=True,features=True);h=h[:,-1:];out={0:z[:,-1]};rs=[t[0] for t in s[0]];banks=[t[1] for t in s[0]];sd=list(s[2]) if self.m.with_side else None
        for r in range(1,max(steps)+1):
            l=self.m.local; a=l.trunk(torch.cat([h]*5,-1));rp=hard(l.typ(a).softmax(-1));addr=hard(l.keyhead(l.key(a)).softmax(-1));rd=rp[...,2:3];w=rp[...,1:2]+rp[...,3:4]
            for i,l in enumerate(self.m.core.blocks):
                extra=None
                if sd is not None:extra,sd[i]=self.m.sides[i](h,sd[i])
                u=l.norm(h);v,g=l.inp(u).chunk(2,-1);g=.5+.49*g.sigmoid();g=g.unflatten(-1,(D//2,2)).mean(-1,keepdim=True).expand(*g.shape[:-1],D//2,2).flatten(-2)
                rr,rs[i]=scan(v.tanh(),g,rs[i]);q=F.normalize(l.readaddr(u)[...,8:],dim=-1);b=banks[i];msg=(addr@b[:,:8])*(rd+w)+(q@b[:,8:])*rp[...,0:1];o=rr+l.combine(u+rr).sigmoid()*l.direct(msg)
                if extra is not None:o=o+extra
                h=h+l.out(o);h=h+l.ff(l.norm2(h))
            h=self.m.core.norm(h)
            if r in steps:out[r]=F.linear(h[:,0],self.m.core.emb.weight)
        return out
PERMS=list(itertools.permutations(range(3)));V=np.arange(8);bits=(V[:,None]>>np.arange(3))&1
base=np.stack([(bits[:,p]*(2**np.arange(3))).sum(1) for p in PERMS]);maps=np.stack([base[i]^j for i in range(6) for j in range(8)])
held=np.array([i*8+j for i in range(6) for j in range(8) if j in (i,(i+4)%8)])
trainids=np.array([i for i in range(48) if i not in held]);nonlinear=np.stack([base[i][V ^ (((V&1)>0)&((V&2)>0)).astype(int)*4]^j for i in range(6) for j in range(8)]);universe=np.concatenate([maps,nonlinear]);reserved={tuple(a) for a in universe}
def gen(r,n,mode):
    x=[];ys=[];records=[]
    for _ in range(n):
        while True:
            look=(mode=='lookup' or (mode=='train' and r.random()<.5));idx=-1
            if look:
                tab=r.permutation(8)
                if tuple(tab) in reserved:continue
            elif mode=='nonlinear':idx=int(r.integers(48));tab=nonlinear[idx]
            else:idx=int(r.choice(held if mode=='held' else trainids));tab=maps[idx]
            order=r.permutation(8);support=order[:6];qs=r.choice(support,2,replace=False) if look else order[6:]
            if not look:
                cand=universe if mode=='nonlinear' else maps;matches=cand[(cand[:,support]==tab[support]).all(1)]
                if not (matches[:,qs]==tab[qs]).all():continue
            break
        pre=''.join(f'{i}{chr(65+int(tab[i]))};' for i in support)
        x.append([list((pre+'?'+str(int(q))+':').encode()) for q in qs]);ys.append((tab[qs]+65).tolist());records.append({'table':tab.tolist(),'support':support.tolist(),'queries':qs.tolist(),'rule':idx,'lookup':bool(look)})
    return np.array(x,dtype=np.int64),np.array(ys,dtype=np.int64),records

def makepanels():
    result={}
    for i,mode in enumerate(['lookup','familiar','held','nonlinear']):
        x,y,rec=gen(np.random.default_rng(813001+i),256,mode);result[mode]={'x':x.tolist(),'y':y.tolist(),'records':rec}
    (P/'panels.json').write_text(json.dumps(result,separators=(',',':')))

@torch.inference_mode()
def evaluate(m,panels):
    m.eval();out={};raw={}
    for mode,rec in panels.items():
        x=torch.tensor(rec['x']);y=torch.tensor(rec['y']);out[mode]={};raw[mode]={}
        pred={i:[] for i in [0,1,2,4,8]};erased=[];swap=[];start=time.perf_counter()
        for xs in x.split(32):
            z=m(xs.flatten(0,1),(0,1,2,4,8))
            for i in pred:pred[i].append(z[i].argmax(-1).reshape(-1,2))
            alt=xs.clone();alt[:,:,1:18:3]=((alt[:,:,1:18:3]-65)^1)+65
            swap.append(m(alt.flatten(0,1),(4,))[4].argmax(-1).reshape(-1,2));er=xs.clone();er[:,:,:18]=32;erased.append(m(er.flatten(0,1),(4,))[4].argmax(-1).reshape(-1,2))
        for i in pred:
            p=torch.cat(pred[i]);good=p==y;out[mode][str(i)]={'answers':int(good.sum()),'pairs':int(good.all(1).sum()),'changed_query':int((p[:,0]!=p[:,1]).sum())};raw[mode][str(i)]=p.tolist()
        a=torch.cat(swap);e=torch.cat(erased);alt_y=((y-65)^1)+65;both=((a==alt_y)&(torch.cat(pred[4])==y));out[mode]['counterfactual']={'both_answers':int(both.sum()),'both_pairs':int(both.all(1).sum()),'swapped_answers':int((a==alt_y).sum()),'erased_answers':int((e==y).sum())};raw[mode]['swapped']=a.tolist();raw[mode]['erased']=e.tolist();out[mode]['seconds']=time.perf_counter()-start
    return out,raw

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--kind',choices=['HH','U']);ap.add_argument('--alpha',type=int,choices=[0,2]);ap.add_argument('--seed',type=int);ap.add_argument('--objective',choices=['joint','direct']);ap.add_argument('--prepare',action='store_true');args=ap.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if args.prepare:makepanels();return
    lock=json.loads((P/'LOCK.json').read_text());assert all(SHA(P/k)==v for k,v in lock.items());torch.manual_seed(args.seed);rng=np.random.default_rng(args.seed);m=Thinking(make(args.kind,args.alpha));m.eval();x=torch.tensor(gen(np.random.default_rng(66),4,'lookup')[0]).flatten(0,1);base=NativeLM(args.kind);base.load_state_dict(m.m.state_dict());base.eval()
    with torch.no_grad():
        z=m(x,(0,))[0];zz=m.m(x)[:,-1];assert torch.equal(z,zz);par=float((base(x)[:,-1]-z).abs().max());assert args.alpha!=0 or par==0
    opt=torch.optim.AdamW(m.parameters(),lr=.0005,betas=(.9,.95),weight_decay=.01);m.train();name=f'{args.kind}-a{args.alpha}-{args.objective}-{args.seed}';out=P/'runs'/name;out.mkdir(parents=True,exist_ok=False);t=time.perf_counter();log=[];seen=set()
    for i in range(256):
        x,y,rec=gen(rng,8,'train');seen.update(bytes(a) for a in x.reshape(-1,x.shape[-1]).astype(np.uint8));x=torch.tensor(x).flatten(0,1);y=torch.tensor(y).flatten();opt.zero_grad(set_to_none=True);z=m(x,(0,4) if args.objective=='joint' else (0,));l=F.cross_entropy(z[0],y);loss=(l+F.cross_entropy(z[4],y))/2 if args.objective=='joint' else l;loss.backward();gn=torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
        if (i+1)%32==0:log.append({'step':i+1,'loss':loss.item(),'direct_loss':l.item(),'grad':float(gn),'seconds':time.perf_counter()-t});print(name,log[-1],flush=True)
    trainsec=time.perf_counter()-t;save_file({k:v.detach().contiguous().cpu() for k,v in m.state_dict().items()},str(out/'weights.safetensors'));torch.save({'opt':opt.state_dict(),'rng':rng.bit_generator.state,'torch_rng':torch.get_rng_state(),'step':256},out/'resume.pt');m.load_state_dict(load_file(str(out/'weights.safetensors')),strict=True);panels=json.loads((P/'panels.json').read_text());metrics,pred=evaluate(m,panels);overlap={mode:sum(bytes(a) in seen for fam in rec['x'] for a in fam) for mode,rec in panels.items()};receipt={'kind':args.kind,'alpha':args.alpha,'objective':args.objective,'seed':args.seed,'parent_sha':SHA(P/f'parent-{args.kind}.safetensors'),'source_lock_sha':SHA(P/'LOCK.json'),'checkpoint_sha':SHA(out/'weights.safetensors'),'resume_sha':SHA(out/'resume.pt'),'params':count(m),'train_sec':trainsec,'targets':256*16,'updates':256,'overlap':overlap,'parity_zero_step':0.0,'alpha0_parent_max_error':par,'metrics':metrics,'log':log};(out/'receipt.json').write_text(json.dumps(receipt,indent=2));(out/'predictions.json').write_text(json.dumps(pred,separators=(',',':')));print(name,'DONE', {k:{i:v['pairs'] for i,v in q.items() if i.isdigit()} for k,q in metrics.items()},flush=True)
if __name__=='__main__':main()
