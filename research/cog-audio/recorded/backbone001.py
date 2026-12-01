"""COG-AUDIO-001: synthetic engineering pilot; one block, fresh weights.
COG recurrences adapted from REPAIR-009 model.py (blob 31c3555521469425d884c700aed01b48c4fab50e); continuous audio input and changed width, not exact released HH/U."""
import argparse, json, math, time, pathlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.io.wavfile import write
D=64; SR=8000; N=8192; FFT=256; HOP=128; K=129; S=3
ROOT=pathlib.Path(__file__).parent

def hard(p): return F.one_hot(p.argmax(-1),p.size(-1)).to(p.dtype)+(p-p.detach())
def scan(z,a,s=None):
    if s is None:s=torch.zeros_like(z[:,0])
    out=[]
    for zc,ac in zip(z.split(64,1),a.split(64,1)):
        A=ac; C=(1-ac)*zc; j=1
        while j<zc.shape[1]:
            A,C=torch.cat((A[:,:j],A[:,j:]*A[:,:-j]),1),torch.cat((C[:,:j],C[:,j:]+A[:,j:]*C[:,:-j]),1);j*=2
        y=A*s[:,None]+C;s=y[:,-1];out.append(y)
    return torch.cat(out,1),s
def delta(k,v,q,g,s,chunk=32):
    out=[]
    for kk,vv,qq,gg in zip(k.split(chunk,1),v.split(chunk,1),q.split(chunk,1),g.split(chunk,1)):
        gg=gg[...,None];system=(gg*(kk@kk.transpose(-1,-2))).tril(-1);rhs=gg*(vv-kk@s)
        u=torch.linalg.solve_triangular(system,rhs,upper=False,unitriangular=True)
        out.append(qq@s+(qq@kk.transpose(-1,-2)).tril()@u);s=s+kk.transpose(-1,-2)@u
    return torch.cat(out,1),s
class Cog(nn.Module):
    def __init__(self,ff):
        super().__init__();self.norm=nn.LayerNorm(D);self.inp=nn.Linear(D,2*D);self.address=nn.Linear(D,32);self.payload=nn.Linear(D,8);self.write=nn.Linear(D,1);self.readaddr=nn.Linear(D,32);self.direct=nn.Linear(8,D);self.combine=nn.Linear(D,D);self.out=nn.Linear(D,D);self.norm2=nn.LayerNorm(D);self.ff=nn.Sequential(nn.Linear(D,ff),nn.GELU(),nn.Linear(ff,D));self.roles=nn.Linear(D,20);self.payload_map=nn.Linear(8,8);nn.init.eye_(self.payload_map.weight);nn.init.zeros_(self.payload_map.bias)
    def forward(self,h,state=None,side=None):
        typ,key,val=self.roles(h).split([4,8,8],-1);role=typ.softmax(-1);addr=key.softmax(-1);a=hard(addr);rp=hard(role);w=rp[...,1:2]+rp[...,3:4];rd=rp[...,2:3];gate=w*a
        u=self.norm(h);z,g=self.inp(u).chunk(2,-1);g=.5+.49*g.sigmoid();g=g.unflatten(-1,(D//2,2)).mean(-1,keepdim=True).expand(*g.shape[:-1],D//2,2).flatten(-2);r,rs=scan(z.tanh(),g,None if state is None else state[0]);s=h.new_zeros(h.size(0),32,8) if state is None else state[1];slot,bg=s[:,:8],s[:,8:];payload=self.payload_map(val.softmax(-1)).tanh();v=payload*rp[...,1:2];zz=v.unsqueeze(-2).expand(-1,-1,8,-1);aa=(1-gate).unsqueeze(-1).expand_as(zz)
        seq,ns=scan(zz.flatten(-2),aa.flatten(-2),slot.flatten(-2));seq=seq.unflatten(-1,(8,8));ns=ns.unflatten(-1,(8,8))
        msg=(a.unsqueeze(-1)*seq).sum(-2);k=F.normalize(self.address(u)[...,8:],dim=-1);q=F.normalize(self.readaddr(u)[...,8:],dim=-1);vbg=self.payload(u).tanh();gb=self.write(u).squeeze(-1).sigmoid().square()*rp[...,0];mb,nb=delta(k,vbg,q,gb,bg);msg=msg*(rd+w)+mb*rp[...,0:1];out=r+self.combine(u+r).sigmoid()*self.direct(msg)
        if side is not None:out=out+side
        h=h+self.out(out);return h+self.ff(self.norm2(h)),(rs,torch.cat((ns,nb),1))
class Side(nn.Module):
    def __init__(self):
        super().__init__();self.norm=nn.LayerNorm(D);self.inp=nn.Linear(D,16);self.action=nn.Linear(D,3);self.axes=nn.Parameter(torch.randn(2,8));self.initial=nn.Parameter(torch.randn(8)*.02);self.proj=nn.Linear(16,D,bias=False);self.register_buffer('retention',torch.logit(torch.tensor([.75,.75,.97,.97,.997,.997,.9999,.9999])));nn.init.zeros_(self.proj.weight)
    def forward(self,h,state=None):
        u=self.norm(h);z,a=self.inp(u).chunk(2,-1);slow,ss=scan(z.tanh(),(a+self.retention).sigmoid(),None if state is None else state[0]);k=F.normalize(self.axes[0],dim=-1);w=F.normalize(self.axes[1]-(self.axes[1]@k)*k,dim=-1);v=.5*k+math.sqrt(.75)*w;axes=torch.stack([k,v]);p=hard(self.action(u).softmax(-1));eye=torch.eye(8,device=h.device,dtype=h.dtype);Hs=eye[None]-2*axes[:,:,None]*axes[:,None,:];A=torch.einsum('bti,ijk->btjk',p,torch.cat([eye[None],Hs],0));s=self.initial[None].expand(len(h),-1) if state is None else state[1];out=[]
        for block in A.split(64,1):
            j=1
            while j<block.size(1):block=torch.cat([block[:,:j],block[:,j:]@block[:,:-j]],1);j*=2
            y=(block@s[:,None,:,None]).squeeze(-1);s=y[:,-1];out.append(y)
        return self.proj(torch.cat([slow,torch.cat(out,1)],-1)),(ss,s)
class Attn(nn.Module):
    def __init__(self,ff):
        super().__init__();self.norm=nn.LayerNorm(D);self.qkv=nn.Linear(D,2*D);self.out=nn.Linear(D,D);self.norm2=nn.LayerNorm(D);self.ff=nn.Sequential(nn.Linear(D,ff),nn.GELU(),nn.Linear(ff,D));self.register_buffer('freq',torch.exp(-math.log(10000)*torch.arange(D//8)/(D//8)),persistent=False)
    def forward(self,h,state=None):
        b,t,d=h.shape;q,k,v=self.qkv(self.norm(h)).split([D,D//2,D//2],-1);q=q.reshape(b,t,4,D//4).transpose(1,2);k=k.reshape(b,t,2,D//4).transpose(1,2);v=v.reshape(b,t,2,D//4).transpose(1,2);p=0 if state is None else state[0].shape[2];th=torch.arange(p,p+t,device=h.device)[:,None]*self.freq;co,si=th.cos(),th.sin()
        def rot(w):
            a,b=w.unflatten(-1,(-1,2)).unbind(-1);return torch.stack((a*co-b*si,a*si+b*co),-1).flatten(-2)
        q,k=rot(q),rot(k)
        if state is not None:k=torch.cat([state[0],k],2);v=torch.cat([state[1],v],2)
        mask=None if p==0 or t==1 else torch.arange(p+t,device=h.device)[None,:]<=torch.arange(p,p+t,device=h.device)[:,None]
        z=F.scaled_dot_product_attention(q,k.repeat_interleave(2,1),v.repeat_interleave(2,1),attn_mask=mask,is_causal=p==0 and t>1).transpose(1,2).reshape(b,t,d)
        h=h+self.out(z);return h+self.ff(self.norm2(h)),(k,v)
class Gru(nn.Module):
    def __init__(self,ff):
        super().__init__();self.norm=nn.LayerNorm(D);self.gru=nn.GRU(D,D,batch_first=True);self.norm2=nn.LayerNorm(D);self.ff=nn.Sequential(nn.Linear(D,ff),nn.GELU(),nn.Linear(ff,D))
    def forward(self,h,state=None):
        r,s=self.gru(self.norm(h),state);h=h+r;return h+self.ff(self.norm2(h)),s
class FrameMLP(nn.Module):
    def __init__(self,ff):
        super().__init__();self.ff=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,ff),nn.GELU(),nn.Linear(ff,D))
    def forward(self,h,state=None):return h+self.ff(h),None
class Model(nn.Module):
    def __init__(self,kind,ff):
        super().__init__();self.kind=kind;self.enc=nn.Linear(K,D);self.out=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,S*K));self.block={'HH-derived':Cog,'U-derived':Cog,'GRU':Gru,'GQA':Attn,'FrameMLP':FrameMLP}[kind](ff)
        if kind=='U-derived':self.side=Side()
    def forward(self,x,state=None):
        h=self.enc(x)
        if self.kind=='U-derived':
            side,ss=self.side(h,None if state is None else state[1]);h,s=self.block(h,None if state is None else state[0],side);s=(s,ss)
        else:h,s=self.block(h,state)
        return self.out(h).reshape(*h.shape[:2],S,K).softmax(-2),s

def num(m):return sum(p.numel() for p in m.parameters())
def matched(kind,target=100000):
    base=num(Model(kind,1));f=max(1,round((target-base)/(2*D+1))+1);return Model(kind,f),f

def synth(seed,count):
    rng=np.random.default_rng(seed);t=np.arange(N)/SR;out=[]
    for i in range(count):
        tones=[]
        for j in range(2):
            y=np.zeros(N)
            for start in np.linspace(-.06,.86,5)+rng.uniform(-.045,.045,5):
                dt=t-start;env=np.minimum(np.maximum(dt,0)/.025,1)*np.exp(-np.maximum(dt,0)/rng.uniform(.08,.2))*(dt>=0)*(dt<.32);f=rng.uniform(65,200) if j==0 else rng.uniform(145,450);phase=2*np.pi*(f*dt+(rng.uniform(-4,4) if j==1 else 0)*np.sin(2*np.pi*4*dt)/4)
                timbre=sum((1/k**(1.6 if j==0 else .8))*np.sin(k*phase+rng.uniform(0,2*np.pi)) for k in range(1,9) if k*f<3700);y+=rng.uniform(.5,1.4)*env*timbre
            tones.append(y)
        y=np.zeros(N)
        for start in np.linspace(0,.88,7)+rng.uniform(-.025,.025,7):
            dt=t-start;pos=np.maximum(dt,0);env=np.exp(-pos/rng.uniform(.025,.07))*(dt>=0)*(dt<.25);y+=rng.uniform(.5,1.4)*env*(.55*rng.normal(size=N)+np.sin(2*np.pi*(60*pos+5*(1-np.exp(-pos*20)))))
        tones.append(y);a=np.asarray(tones,dtype=np.float32);a=a/(np.sqrt(np.mean(a*a,axis=-1,keepdims=True))+1e-6)*rng.uniform(.06,.2,(3,1));a=a/max(1,np.max(np.abs(a.sum(0)))*1.05);out.append(a)
    return torch.tensor(np.array(out),dtype=torch.float32)
def spec(a):return torch.stft(a,FFT,HOP,window=torch.hann_window(FFT),return_complex=True)
def features(w):
    mix=spec(w.sum(1));return torch.log1p(mix.abs()).transpose(1,2),mix
def estimates(m,mix):return m.permute(0,2,3,1)*mix[:,None]
def reconstruct(m,mix):return torch.istft(estimates(m,mix).flatten(0,1),FFT,HOP,window=torch.hann_window(FFT),length=N).reshape(-1,S,N)
def sisdr(y,x):
    y=y-y.mean(-1,keepdim=True);x=x-x.mean(-1,keepdim=True);p=(y*x).sum(-1,keepdim=True)/(x.square().sum(-1,keepdim=True)+1e-8)*x
    return 10*torch.log10((p.square().sum(-1)+1e-8)/((y-p).square().sum(-1)+1e-8))
def state_bytes(s):
    if s is None:return 0
    if isinstance(s,(list,tuple)):return sum(state_bytes(x) for x in s)
    return s.numel()*s.element_size()
@torch.no_grad()
def evaluate(model,x,mix,truth):
    model.eval();m,s=model(x);pred=reconstruct(m,mix);score=sisdr(pred,truth);parts=[];s=None
    for p in x.split(13,1):v,s=model(p,s);parts.append(v)
    err=(torch.cat(parts,1)-m).abs().max().item();cons=(pred.sum(1)-truth.sum(1)).abs().max().item();xx=x[:1];sizes={}
    for n in (64,256,1024):
        sx=xx.repeat(1,math.ceil(n/xx.size(1)),1)[:,:n];_,ss=model(sx);sizes[str(n)]=state_bytes(ss)
    for _ in range(2):model(xx)
    ts=[]
    for _ in range(5):t=time.perf_counter();model(xx);ts.append((time.perf_counter()-t)*1000)
    return dict(si_sdr_db=score.mean().item(),per_stem_db=score.mean(0).tolist(),clip_scores=score.tolist(),chunk_mask_max_error=err,mixture_max_error=cons,state_bytes=sizes,frame_core_median_ms=float(np.median(ts)))
def main():
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=60);p.add_argument('--seeds',type=int,nargs='+',default=[11,23,37]);args=p.parse_args();torch.set_num_threads(1)
    train=synth(101,192);held=synth(202,48);x,mix=features(train);tx,tm=features(held);ref=spec(train.flatten(0,1)).reshape(len(train),S,K,-1);base=sisdr(held.sum(1)[:,None].expand_as(held),held)
    res={'protocol':{'steps':args.steps,'seeds':args.seeds,'train_clips':len(train),'held_clips':len(held),'sr':SR,'n_samples':N,'fft':FFT,'hop':HOP,'batch':8,'target_params':100000,'optimizer':'AdamW lr=.001','objective':'complex spectral L1, real mixture-consistent masks','train_seed':101,'held_seed':202,'threads':1,'torch':str(torch.__version__)},'mixture_baseline_db':base.mean().item(),'mixture_per_stem_db':base.mean(0).tolist(),'runs':[]}
    for seed in args.seeds:
        g=torch.Generator().manual_seed(seed+100);batches=torch.randint(len(train),(args.steps,8),generator=g)
        for kind in ('FrameMLP','GRU','GQA','HH-derived','U-derived'):
            torch.manual_seed(seed);model,ff=matched(kind);opt=torch.optim.AdamW(model.parameters(),lr=.001);model.train();t=time.perf_counter();losses=[]
            for batch in batches:
                m,_=model(x[batch]);loss=(estimates(m,mix[batch])-ref[batch]).abs().mean();opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step();losses.append(loss.item())
            seconds=time.perf_counter()-t;r=evaluate(model,tx,tm,held);r.update(kind=kind,seed=seed,params=num(model),ff=ff,train_seconds=seconds,train_loss_first=float(np.mean(losses[:10])),train_loss_last=float(np.mean(losses[-10:])))
            res['runs'].append(r);(ROOT/'results.json').write_text(json.dumps(res,indent=2));torch.save({'model':model.state_dict(),'kind':kind,'ff':ff,'seed':seed},ROOT/f'{kind}_{seed}.pt');print(kind,seed,r['params'],round(r['si_sdr_db'],3),round(seconds,2),r['state_bytes'],flush=True)
            if seed==args.seeds[0]:
                with torch.no_grad():m,_=model(tx[:1]);pred=reconstruct(m,tm[:1])[0]
                for j,name in enumerate(['bass_like','lead_like','percussion_like']):write(ROOT/f'{kind}_{name}.wav',SR,pred[j].numpy().astype('float32'))
    write(ROOT/'example_mixture.wav',SR,held[0].sum(0).numpy().astype('float32'))
    for j,name in enumerate(['bass_like','lead_like','percussion_like']):write(ROOT/f'ground_truth_{name}.wav',SR,held[0,j].numpy().astype('float32'))
if __name__=='__main__':main()
