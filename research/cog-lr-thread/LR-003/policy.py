import sys,json,time
import torch
from torch import nn
from torch.nn import functional as F
from experiment import ROOT,Reasoner,MAX
from hidden import data,tables,P,PROG,DEP,exec_program
class Policy(nn.Module):
 def __init__(self):
  super().__init__();self.enc=nn.Sequential(nn.Linear(35,64),nn.GELU(),nn.Linear(64,64),nn.GELU());self.glob=nn.Sequential(nn.Linear(192,64),nn.GELU());self.gru=nn.GRUCell(64,64);self.head=nn.Linear(64,3)
 def step(self,p,goal,T,h):
  cand=torch.einsum('bsi,boij->bsoj',p,T);dots=torch.stack([(p*goal).sum(-1),(cand[:,:,0]*goal).sum(-1),(cand[:,:,1]*goal).sum(-1)],-1);x=torch.cat([p,goal,cand.flatten(-2),dots],-1);enc=self.enc(x).mean(1);h=self.gru(self.glob(torch.cat([enc,T.flatten(1)],-1)),h);return self.head(h),cand,h
@torch.no_grad()
def trans(m,b):
 op=F.one_hot(torch.arange(2),3).float();sel=m.selector(op).softmax(-1);v=torch.einsum('ao,bonv->banv',sel,b);return m.decoder(v).softmax(-1)
def train(kind,seed):
 torch.manual_seed(seed+1000);g=torch.Generator().manual_seed(seed+200);m=Reasoner('structured');m.load_state_dict(torch.load(ROOT/f'{kind}_structured_end_{seed}.pt',weights_only=True));m.eval();p=Policy();opt=torch.optim.AdamW(p.parameters(),lr=.001);t=time.monotonic();log=[]
 for i in range(800):
  b,mp,ds,out,q,y,r,match,ident,ids=data(g,128,kind,True);T=trans(m,b);r=match.float().argmax(-1);d=DEP[r];ops=PROG[r];z=F.one_hot(ds,8).float();goal=F.one_hot(out,8).float();h=z.new_zeros(len(z),64);ix=torch.arange(len(z));pred=[]
  for k in range(4):
   logits,c,h=p.step(z,goal,T,h);pred.append(logits);z=torch.where((ops[:,k]<2)[:,None,None],c[ix,:,ops[:,k].clamp(max=1)],z)
  mask=torch.arange(4)[None,:]<=d[:,None];loss=F.cross_entropy(torch.stack(pred,1)[mask],ops[:,:4][mask]);opt.zero_grad(set_to_none=True);loss.backward();opt.step()
  if (i+1)%200==0:log.append(dict(step=i+1,loss=float(loss.detach())));print(kind,seed,log[-1],flush=True)
 dt=time.monotonic()-t;tag=f'policy_{kind}_{seed}';torch.save(p.state_dict(),ROOT/f'{tag}.pt');p.eval();s,ev=evaluate(m,p,kind,seed);(ROOT/f'{tag}.json').write_text(json.dumps(dict(kind=kind,seed=seed,params=sum(x.numel() for x in p.parameters()),steps=800,episodes=102400,training_seconds=dt,evaluation_seconds=ev,log=log,summary=s),indent=2));print(kind,seed,'complete',s,flush=True)
@torch.no_grad()
def evaluate(m,p,kind,seed):
 rows=[];g=torch.Generator().manual_seed(888392);t=time.monotonic()
 for depth in range(1,6):
  for _ in range(8):
   b,mp,ds,out,q,y,r,_,_,ids=data(g,128,kind,False,depth);T=trans(m,b);z=F.one_hot(ds,8).float();goal=F.one_hot(out,8).float();qry=F.one_hot(q,8).float();h=z.new_zeros(len(z),64);ix=torch.arange(len(z));stop=torch.full((len(z),),9,dtype=torch.long);acts=[]
   for k in range(9):
    logits,c,h=p.step(z,goal,T,h);action=logits.argmax(-1);active=stop==9;stop=torch.where(active&(action==2),k,stop);go=active&(action<2)&(k<8);z=torch.where(go[:,None,None],c[ix,:,action.clamp(max=1)],z);qry=torch.where(go[:,None],torch.einsum('bi,bij->bj',qry,T[ix,action.clamp(max=1)]),qry);acts.append(torch.where(go,action,2))
   pr=qry.argmax(-1);consistent=(z.argmax(-1)==out).all(-1);true=tables(mp,62);match=(true.gather(2,ds[:,None].expand(-1,62,-1))==out[:,None]).all(-1);ys=true.gather(2,q[:,None,None].expand(-1,62,1)).squeeze(-1);ident=(~match|(ys==y[:,None])).all(-1);oracle=ys[ix,match.float().argmax(-1)];lt=tables(T.argmax(-1),62);lm=(lt.gather(2,ds[:,None].expand(-1,62,-1))==out[:,None]).all(-1);sel=lm.float().argmax(-1);search,search_stop=exec_program(m,b,q,sel);act=torch.stack(acts,1)
   for j in range(len(z)):
    rows.append(dict(depth=depth,maps=ids[j].tolist(),demo_x=ds[j].tolist(),demo_y=out[j].tolist(),q=int(q[j]),target=int(y[j]),rule=P[int(r[j])],identifiable=bool(ident[j]),oracle=int(oracle[j]),search=int(search[j]),search_coverage=bool(lm[j].any()),policy=int(pr[j]),support_consistent=bool(consistent[j]),stop=int(stop[j]),program=''.join('FG'[a] for a in act[j].tolist() if a<2)))
 s=[]
 for d in range(1,6):
  a=[r for r in rows if r['depth']==d];i=[r for r in a if r['identifiable']];s.append(dict(depth=d,n=len(a),identifiable=len(i),policy_correct=sum(r['policy']==r['target'] and r['stop']<=8 for r in a),policy_ident_correct=sum(r['policy']==r['target'] and r['stop']<=8 for r in i),support_consistent=sum(r['support_consistent'] and r['stop']<=8 for r in a),stopped=sum(r['stop']<=8 for r in a),exact_program=sum(r['program']==r['rule'] and r['stop']<=8 for r in a),search_correct=sum(r['search']==r['target'] for r in a),search_ident_correct=sum(r['search']==r['target'] for r in i),oracle_correct=sum(r['oracle']==r['target'] for r in a),search_coverage=sum(r['search_coverage'] for r in a)))
 (ROOT/f'policy_{kind}_{seed}_predictions.json').write_text(json.dumps(rows));return s,time.monotonic()-t
if __name__=='__main__':train(sys.argv[1],int(sys.argv[2]))
