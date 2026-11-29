import hashlib,time,json
from pathlib import Path
import numpy as np,torch
from model import NativeLM
ROOT=Path(__file__).parent;PRE=ROOT.parent/'cog_lr_002'
EXPECTED={'HH':'4f44bbdec29c96ffd0581259983a1bdaf7a150a4e9496587379c166648c9feaa','U':'4be1e2a86116d39c13ed9887e1a6dba840e6cb9dcc1b012bce8d050e307d0b4a'}
torch.set_num_threads(2);torch.set_num_interop_threads(1)
def gen(n,seed):
 r=np.random.default_rng(seed);seen=set();ms=[];xs=[]
 while len(ms)<n:
  m=r.integers(8,size=8);k=tuple(m)
  if k in seen or len(set(m))==8:continue
  seen.add(k);ms.append(m);x=[94]
  for j in r.permutation(8):x.extend([65+j,62,65+m[j],59])
  x.extend([63,65,49,61]);xs.append(x)
 return torch.tensor(np.array(xs)),torch.tensor(np.array(ms))
@torch.no_grad()
def main():
 x,mp=gen(8192,2026112903);res={};print('data generated',flush=True)
 for kind,digest in EXPECTED.items():
  ck=PRE/f'{kind}_aux.pt';assert hashlib.sha256(ck.read_bytes()).hexdigest()==digest
  m=NativeLM(kind);m.load_state_dict(torch.load(ck,weights_only=True));m.eval();slots=[];dec=[];t=time.monotonic()
  for xx in x.split(128):
   _,state=m(xx,carry=True);s=state[0][0][1][:,:8];slots.append(s);dec.append(m.payload_probe[0](s))
  slots=torch.cat(slots);dec=torch.cat(dec);res[kind]={'slots':slots,'logits':dec};print(kind,'bank exact',int((dec.argmax(-1)==mp).all(-1).sum()),'of',len(mp),'seconds',time.monotonic()-t,flush=True)
 torch.save({'maps':mp,'inputs':x,**res},ROOT/'bank_cache.pt');print('cache saved',flush=True)
if __name__=='__main__':main()
