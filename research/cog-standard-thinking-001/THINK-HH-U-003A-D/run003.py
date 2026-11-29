import argparse, hashlib, json, math, time, itertools
from pathlib import Path
import numpy as np, torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file
from model import NativeLM, D, hard, scan, count
from variants import fresh, tensor_bytes
P=Path(__file__).resolve().parent
SHA=lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
ARMS=['NN','SS','RR','BB','A0','GRU']
class GRU(nn.Module):
    def __init__(self):
        super().__init__(); self.emb=nn.Embedding(256,128); self.r=nn.GRU(128,512,batch_first=True); self.proj=nn.Linear(512,128); self.norm=nn.LayerNorm(128)
    def forward(self,x,state=None,carry=False,features=False):
        z,s=self.r(self.emb(x),state); h=self.norm(self.proj(z)); logits=F.linear(h,self.emb.weight)
        if features:return logits,s,h
        return (logits,s) if carry else logits

def make(arm,seed=33001):
    torch.manual_seed(seed)
    if arm=='GRU':return GRU()
    m=NativeLM('A0') if arm=='A0' else fresh(arm,9301)
    p=P/'parents'/f'{arm}.safetensors'; rec=json.loads((P/'parents'/f'{arm}.json').read_text()); assert SHA(p)==rec['sha256']; m.load_state_dict(load_file(str(p)),strict=True); assert count(m)==rec['parameters']; return m

def flatten_state(s):
    if torch.is_tensor(s):return [s]
    if isinstance(s,(tuple,list)):return sum([flatten_state(v) for v in s],[])
    return []
class ProtectedThink(nn.Module):
    """Same high-level Q/M/H contract; native memory reads differ by backbone."""
    def __init__(self,m,arm,mode):
        super().__init__(); self.m=m;self.arm=arm;self.mode=mode
        # Identical additional parameter budget across anchored/learned families.
        if mode=='learned':
            self.adapt=nn.Sequential(nn.Linear(2*D,32),nn.GELU(),nn.Linear(32,D+12+1));nn.init.zeros_(self.adapt[-1].weight);nn.init.zeros_(self.adapt[-1].bias)
        self.last_diagnostic={}
    def decode(self,h):
        return F.linear(h[:,0],self.m.emb.weight if self.arm=='GRU' else self.m.core.emb.weight)
    def forward(self,x,steps=(0,4),diagnostic=False):
        m=self.m; z,s,h=m(x,carry=True,features=True);Q=h[:,-1:];out={0:z[:,-1]};
        if max(steps)==0:return out
        # Query processing is separated from source evidence; M never receives reasoning writes.
        _,M=m(x[:,:-3],carry=True); snaps=[t.detach().clone() for t in flatten_state(M)] if diagnostic else None
        H=Q; cog=self.arm not in ('A0','GRU');
        if cog:
            _,_,ax=m.local(x,m.core.emb); t0,k0,_=ax; t0=t0[:,-1:];k0=k0[:,-1:]
            work=[st[0] for st in s[0]]; sides=list(s[2]) if m.with_side else None
        for i in range(1,max(steps)+1):
            old=H
            if self.mode=='learned':
                a=self.adapt(torch.cat([H,Q],-1));offset,route,gate=a.split([D,12,1],-1);u=H+offset;g=gate.sigmoid()
            else:u=H;route=None;g=.5
            if cog:
                ty=t0 if route is None else t0+route[...,:4];key=k0 if route is None else k0+route[...,4:];rp=hard(ty.softmax(-1));addr=hard(key.softmax(-1));rd=rp[...,2:3];w=rp[...,1:2]+rp[...,3:4];
                for j,l in enumerate(m.core.blocks):
                    extra=None
                    if sides is not None and m.sides[j] is not None:extra,sides[j]=m.sides[j](u,sides[j])
                    a=l.norm(u);v,r=l.inp(a).chunk(2,-1);r=.5+.49*r.sigmoid();r=r.unflatten(-1,(D//2,2)).mean(-1,keepdim=True).expand(*r.shape[:-1],D//2,2).flatten(-2)
                    rr,work[j]=scan(v.tanh(),r,work[j]);q=F.normalize(l.readaddr(a)[...,8:],dim=-1);bank=M[0][j][1];msg=(addr@bank[:,:8])*(rd+w)+(q@bank[:,8:])*rp[...,0:1];o=rr+l.combine(a+rr).sigmoid()*l.direct(msg)
                    if extra is not None:o=o+extra
                    u=u+l.out(o);u=u+l.ff(l.norm2(u))
                f=m.core.norm(u)
            elif self.arm=='A0':
                # Original GQA queries the immutable prefix KV; discard the newly returned KV.
                for j,l in enumerate(m.core.blocks):u,_=l(u,M[0][j]);
                f=m.core.norm(u)
            else:
                # Original GRU recurrence rereads a fixed evidence state.
                v,_=m.r(u,M);f=m.norm(m.proj(v))
            # Fixed anchor; learned residual gated by H,Q, with Q retained at every step.
            H=(.5*Q+.5*f) if self.mode=='anchored' else old+g*(f-old)
            if i in steps:out[i]=self.decode(H)
        if diagnostic:
            self.last_diagnostic={'evidence_immutable':all(torch.equal(a,b) for a,b in zip(snaps,flatten_state(M))), 'evidence_bytes_per_example':tensor_bytes(M)//len(x),'query_bytes_per_example':Q.numel()*Q.element_size()//len(x)}
        return out

def world_split(a,b,va,vb):
    # exact disjoint canonical world, independent of record order
    s=bytes([a,b,va,vb]);return int.from_bytes(hashlib.sha256(s).digest()[:4],'big')%5==0

def make_worlds():
    pools=[[],[]]
    for a,b in itertools.combinations(range(8),2):
        for va,vb in itertools.permutations(range(8),2):pools[int(world_split(a,b,va,vb))].append((a,b,va,vb))
    return pools

def render(w,rev):
    a,b,va,vb=w;rs=[(a,va),(b,vb)];
    if rev:rs=rs[::-1]
    prefix=''.join(f'{k}{chr(65+v)};' for k,v in rs)
    return [list((prefix+'?'+str(k)+':').encode()) for k in (a,b)],[va+65,vb+65]

def prepare():
    train,held=make_worlds();rng=np.random.default_rng(33001);t=[];y=[]
    for i in range(512*16):
        x,a=render(train[int(rng.integers(len(train)))],bool(rng.integers(2)));t.append(x);y.append(a)
    # All held worlds, one randomized order per world, no overlap in actual canonical records.
    d=[render(w,bool(rng.integers(2))) for w in held]
    np.savez_compressed(P/'lookup.npz',train=np.array(t,np.uint8).reshape(512,16,2,9),target=np.array(y,np.uint8).reshape(512,16,2),dev=np.array([a for a,b in d],np.uint8),devtarget=np.array([b for a,b in d],np.uint8),langidx=rng.integers(1024,size=512))
    print('worlds',len(train),len(held))

@torch.inference_mode()
def evaluate(m,x,y,lang):
    m.eval();pred=[];lp=[]
    for z in x.split(32):
        q=m(z.flatten(0,1))[:,-1];pred.append(q.argmax(-1).reshape(-1,2));lp.append(q.log_softmax(-1).reshape(len(z),2,-1))
    a=torch.cat(pred);good=a==y;probs=torch.cat(lp);l=[]
    for z in lang.split(16):l.append(F.cross_entropy(m(z[:,:-1]).transpose(1,2),z[:,1:],reduction='none').mean(-1))
    return {'answers':int(good.sum()),'pairs':int(good.all(-1).sum()),'n':len(y),'changed':int((a[:,0]!=a[:,1]).sum()),'bpb':float(torch.cat(l).mean()/math.log(2)), 'prediction':a.tolist(),'target_nll':float(-probs.gather(-1,y[...,None]).mean())}

def preflight():
    data=np.load(P/'lookup.npz'); x=torch.tensor(data['dev'][:8],dtype=torch.long).flatten(0,1);y=torch.tensor(data['devtarget'][:8],dtype=torch.long).flatten();res=[]
    for arm in ARMS:
        m=make(arm).eval();
        with torch.no_grad():
            base=m(x)[:,-1];_,s=m(x[:,:-3],carry=True);z=m(x[:,-3:],state=s)[:,-1];err=float((base-z).abs().max());assert err<.002
        for mode in ['direct','anchored','learned']:
            m=make(arm).eval();w=ProtectedThink(m,arm,mode);steps=(0,) if mode=='direct' else (0,4)
            z=w(x,steps,True);par=float((z[0]-m(x)[:,-1]).abs().max());assert par==0
            loss=F.cross_entropy(z[steps[-1]],y);loss.backward();grads=[p.grad for p in w.parameters() if p.grad is not None];finite=bool(grads and all(torch.isfinite(g).all() for g in grads));assert finite
            row={'arm':arm,'mode':mode,'base_parameters':count(m),'parameters':count(w),'chunk_max_error':err,'zero_step_error':par,'finite_gradient':finite,**w.last_diagnostic}
            if mode!='direct':assert row['evidence_immutable']
            if mode=='learned':row['adapter_grad_norm']=float(sum(p.grad.square().sum() for p in w.adapt.parameters() if p.grad is not None).sqrt());assert row['adapter_grad_norm']>0
            res.append(row);print(row,flush=True)
    (P/'preflight.json').write_text(json.dumps(res,indent=2))

def train(arm):
    d=np.load(P/'lookup.npz');lt=np.load(P/'language_tape.npz');t=lambda x:torch.tensor(x,dtype=torch.long)
    x,y,dx,dy=t(d['train']),t(d['target']),t(d['dev']),t(d['devtarget']);lang=t(lt['train']);dev=t(lt['dev']);m=make(arm);o=torch.optim.AdamW(m.parameters(),lr=.0005,betas=(.9,.95),weight_decay=.01);folder=P/'runs'/arm;folder.mkdir(parents=True,exist_ok=False);a=evaluate(m,dx,dy,dev);records={'0':a};print(arm,0,{k:v for k,v in a.items() if k!='prediction'},flush=True)
    for i in range(512):
        m.train();o.zero_grad(set_to_none=True);z=m(x[i].flatten(0,1))[:,-1];f=F.cross_entropy(z,y[i].flatten());l=lang[d['langidx'][i]:d['langidx'][i]+1];ll=F.cross_entropy(m(l[:,:-1]).transpose(1,2),l[:,1:]);(f+ll).backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);o.step()
        if (i+1)%128==0:
            a=evaluate(m,dx,dy,dev);records[str(i+1)]=a;print(arm,i+1,{k:v for k,v in a.items() if k!='prediction'},flush=True)
            save_file({k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()},str(folder/'weights.safetensors')); torch.save({'optimizer':o.state_dict(),'torch_rng':torch.get_rng_state(),'step':i+1},folder/'resume.pt');(folder/'results.json').write_text(json.dumps(records,separators=(',',':')))
    m2=make(arm);m2.load_state_dict(load_file(str(folder/'weights.safetensors')),strict=True);r=evaluate(m2,dx,dy,dev);assert r['prediction']==records['512']['prediction'];print('COMPLETE',arm,flush=True)
    (folder/'receipt.json').write_text(json.dumps({'arm':arm,'seed':33001,'steps':512,'targets':512*32,'language_targets':512*64,'params':count(m),'weights_sha':SHA(folder/'weights.safetensors'),'resume_sha':SHA(folder/'resume.pt'),'protocol_sha':SHA(P/'PROTOCOL.md'),'source_sha':SHA(P/'run003.py'),'data_sha':SHA(P/'lookup.npz'),'language_sha':SHA(P/'language_tape.npz'),'parent':None if arm=='GRU' else SHA(P/'parents'/f'{arm}.safetensors'),'reload_prediction_parity':True},indent=2))
if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1);a=argparse.ArgumentParser();a.add_argument('--prepare',action='store_true');a.add_argument('--preflight',action='store_true');a.add_argument('--arm',choices=ARMS);r=a.parse_args();
    if r.prepare:prepare()
    elif r.preflight:preflight()
    else:train(r.arm)
