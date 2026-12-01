"""Recorded-music bridge: MUSDB-HQ-style 44.1kHz stereo WAV stems, causal band backbones.
This is a new research runner, not a pretrained or qualified separator. No test loading during fitting.
"""
import argparse, hashlib, json, math, pathlib, random, time
import numpy as np, soundfile as sf, torch
from torch import nn
import backbone001 as b
SR=44100; FFT=2048; HOP=512; K=FFT//2+1; D=64
BANDS=(0,8,16,32,64,128,192,256,384,512,768,K)
STEMS=('bass','drums','other','vocals')
ARMS=('band-HH','band-U','band-GRU','band-GQA')
class MusicModel(nn.Module):
 def __init__(self,kind,ff):
  super().__init__();self.kind=kind;self.enc=nn.ModuleList();self.head=nn.ModuleList()
  for lo,hi in zip(BANDS,BANDS[1:]):
   w=hi-lo;self.enc.append(nn.Sequential(nn.Linear(3*w,32),nn.LayerNorm(32),nn.GELU()));self.head.append(nn.Sequential(nn.Linear(D+32,48),nn.GELU(),nn.Linear(48,8*w)))
  self.merge=nn.Linear(32*(len(BANDS)-1),D);self.block={'band-HH':b.Cog,'band-U':b.Cog,'band-GRU':b.Gru,'band-GQA':b.Attn}[kind](ff)
  if kind=='band-U':self.side=b.Side()
 def forward(self,x,state=None):
  a,c=x.reshape(*x.shape[:2],2,K).unbind(2);aa,cc=a.expm1(),c.expm1();pan=(aa-cc)/(aa+cc+.02);local=[]
  for enc,lo,hi in zip(self.enc,BANDS,BANDS[1:]):local.append(enc(torch.cat([a[...,lo:hi],c[...,lo:hi],pan[...,lo:hi]],-1)))
  h=self.merge(torch.cat(local,-1));
  if self.kind=='band-U':z,ss=self.side(h,None if state is None else state[1]);h,s=self.block(h,None if state is None else state[0],z);s=(s,ss)
  else:h,s=self.block(h,state)
  return torch.cat([head(torch.cat((h,l),-1)).reshape(*h.shape[:2],4,2,hi-lo) for head,l,lo,hi in zip(self.head,local,BANDS,BANDS[1:])],-1).softmax(2),s

def matched(kind,target):
 base=b.num(MusicModel(kind,1));ff=round((target-base)/(2*D+1))+1
 if ff<1:raise ValueError(f'target {target} below minimum {base}')
 return MusicModel(kind,ff),ff

def stft(x):
 return torch.stft(x.reshape(-1,x.shape[-1]),FFT,HOP,window=torch.hann_window(FFT,device=x.device),return_complex=True).reshape(*x.shape[:-1],K,-1)
def features(z):return z.abs().log1p().permute(0,3,1,2).flatten(2)
def estimates(mask,z):return mask.permute(0,2,3,4,1)*z[:,None]
def recon(z,n):return torch.istft(z.reshape(-1,K,z.shape[-1]),FFT,HOP,window=torch.hann_window(FFT,device=z.device),length=n).reshape(*z.shape[:-2],n)

def manifest(root,path):
 d=json.loads(path.read_text());tr=d['train'];va=d['dev'];assert tr and va and not set(tr)&set(va) and len(tr)==len(set(tr)) and len(va)==len(set(va))
 out={}
 for name,entries in [('train',tr),('dev',va)]:
  out[name]=[]
  for rel in entries:
   # Restrict fit inputs to the official train directory. Keep held test out of the process.
   p=(root/rel).resolve();assert p.is_relative_to((root/'train').resolve()) and p.is_dir(),rel
   fs=[p/(s+'.wav') for s in STEMS];info=[sf.info(str(f)) for f in fs];assert all(q.samplerate==SR and q.channels==2 for q in info),rel
   assert len(set(q.frames for q in info))==1 and info[0].frames>FFT,rel
   out[name].append((rel,fs,info[0].frames))
 return out

def clip(entry,n,rng):
 _,fs,length=entry;start=int(rng.integers(max(1,length-n+1)));a=[]
 for f in fs:
  q,sr=sf.read(str(f),start=start,frames=n,dtype='float32',always_2d=True);q=np.pad(q,((0,n-len(q)),(0,0)));a.append(q.T)
 return np.asarray(a,dtype=np.float32)

@torch.no_grad()
def dev_eval(m,entries,n,device,seed=7001,per_track=2):
 m.eval();rng=np.random.default_rng(seed);rows=[]
 for item in entries:
  for j in range(per_track):
   y=torch.from_numpy(clip(item,n,rng)[None]).to(device);z=stft(y.sum(1));mask,state=m(features(z));pred=recon(estimates(mask,z),n);active=y.square().sum((2,3))[0]>1e-5
   si=b.sisdr(pred.flatten(2),y.flatten(2))[0];sdr=10*torch.log10((y.square().sum((2,3))[0]+1e-8)/((pred-y).square().sum((2,3))[0]+1e-8));rows.append(dict(track=item[0],crop=j,si_sdr=[float(v) if bool(a) else None for v,a in zip(si,active)],sdr=[float(v) if bool(a) else None for v,a in zip(sdr,active)],mix_max=float((pred.sum(1)-y.sum(1)).abs().max())))
 vals=[v for row in rows for v in row['si_sdr'] if v is not None];return {'mean_active_source_si_sdr':float(np.mean(vals)) if vals else None,'rows':rows}

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=pathlib.Path,required=True);p.add_argument('--manifest',type=pathlib.Path,required=True);p.add_argument('--arm',choices=ARMS,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--params',type=int,default=1000000);p.add_argument('--steps',type=int,required=True);p.add_argument('--batch',type=int,default=4);p.add_argument('--seconds',type=float,default=4);p.add_argument('--device',default='cuda');p.add_argument('--out',type=pathlib.Path,required=True);p.add_argument('--eval-every',type=int,default=1000);a=p.parse_args();assert a.steps>0 and a.eval_every>0 and a.batch>0 and a.seconds>0;torch.set_num_threads(1);torch.manual_seed(a.seed);np.random.seed(a.seed);random.seed(a.seed);dev=torch.device(a.device);assert dev.type!='cuda' or torch.cuda.is_available(),'CUDA requested but unavailable';ds=manifest(a.root,a.manifest);n=int(a.seconds*SR);assert n>FFT;g=np.random.default_rng(a.seed+100);m,ff=matched(a.arm,a.params);m=m.to(dev);opt=torch.optim.AdamW(m.parameters(),lr=.001);a.out.mkdir(parents=True,exist_ok=True);metrics=[];losses=[];t=time.perf_counter();
 for step in range(1,a.steps+1):
  m.train();y=torch.from_numpy(np.stack([clip(ds['train'][int(g.integers(len(ds['train'])))],n,g) for _ in range(a.batch)])).to(dev);ref=stft(y);z=ref.sum(1);mask,_=m(features(z));loss=((estimates(mask,z)-ref).abs().mean((2,3,4))/(ref.abs().mean((2,3,4))+.01)).mean();assert torch.isfinite(loss);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();losses.append(float(loss.detach()));
  if step%a.eval_every==0 or step==a.steps:
   ev=dev_eval(m,ds['dev'],n,dev);metrics.append(dict(step=step,loss_mean_last=float(np.mean(losses[-100:])),dev=ev));ck={'kind':a.arm,'ff':ff,'seed':a.seed,'step':step,'params':b.num(m),'sample_rate':SR,'fft':FFT,'hop':HOP,'stems':STEMS,'state_dict':m.state_dict(),'optimizer':opt.state_dict(),'numpy_rng':g.bit_generator.state,'torch_rng':torch.random.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if dev.type=='cuda' else []};torch.save(ck,a.out/f'step_{step}.pt');report={'arm':a.arm,'seed':a.seed,'steps':step,'params':b.num(m),'elapsed_s':time.perf_counter()-t,'split_sha256':hashlib.sha256(a.manifest.read_bytes()).hexdigest(),'train_tracks':[v[0] for v in ds['train']],'dev_tracks':[v[0] for v in ds['dev']],'losses':losses,'evaluations':metrics,'device':str(dev)};(a.out/'report.json').write_text(json.dumps(report,indent=2));print('STEP',step,'DEV SI-SDR',ev['mean_active_source_si_sdr'],flush=True)
if __name__=='__main__':main()
