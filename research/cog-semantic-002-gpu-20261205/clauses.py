"""Competing event text, with clause-level evidence binding as a controlled ablation."""
import json,random,re,statistics,time
import torch
from torch import nn
from torch.nn import functional as F
from parent import Semantic, P,A,D,TOK,surface,choose,loss,parse
TOK=dict(TOK)
for w in ('confirmed','proposed','was','only','event',';',':','that','it'):
    if w not in TOK:TOK[w]=len(TOK)
T,V=40,6
SEEDS=(107,113,127)
ARMS=('local_global','local_clause','attention_global','attention_clause')
PANELS=('seen_frame','held_status_frame','held_frame_plus_transfer')
STEPS,B,N=420,24,384

def sentence(fact,core,frame):
    raw='confirmed' if fact else 'proposed'
    if frame==0:return raw+': '+core.rstrip('.')
    if frame==1:return core.rstrip('.')+' was '+raw
    if frame==2:return 'that '+core.rstrip('.')+' was '+raw  # unseen subordinate form
    raise ValueError(frame)

def fixtures(n,seed,split):
    rng=random.Random(seed)
    form=random.Random(seed+163)
    train=split=='train'
    rows=[[] for _ in range(7)]
    for _ in range(n):
        def names(k,start):
            f=[]
            while len(f)<k:
                z=start+''.join(rng.choices('abcdefghijklmnopqrstuvwxyz',k=4))
                if z not in f:f.append(z)
            return f
        p=names(P,'p' if train else 'u');o=names(A,'q' if train else 'v')
        a,b,c,d=rng.sample(range(P),4); i,j=rng.sample(range(A),2)
        available=[v for v in range(P) if v not in (a,b,c,d)]
        state=[[rng.choice(available),rng.choice(available)] for _ in range(A)]
        f=rng.randrange(2);g=rng.randrange(2)
        if train:
            frame=form.randrange(2);frame2=form.randrange(2)
            cells=[tuple(form.randrange(2) for _ in range(3)) for _ in range(3)]
        else:
            frame=1 if split=='seen_frame' else 2
            frame2=frame
            cells=[(0,0,0),(1,1,int(split=='held_frame_plus_transfer')),(1,0,1)]
        a0=surface(p[a],p[b],o[i],f,cells[0])
        a1=surface(p[a],p[b],o[i],f,cells[1])
        ar=surface(p[b],p[a],o[i],f,cells[0])
        b0=surface(p[c],p[d],o[j],g,cells[2])
        if rng.randrange(2):
            frames=[frame2,frame]
            perm=True
        else:frames=[frame,frame2];perm=False
        def packet(x,y,xa=True,ya=False):
            pair=[sentence(xa,x,frames[0]),sentence(ya,y,frames[1])]
            return pair[::-1] if perm else pair
        combos=[packet(a0,b0),packet(a0,b0)[::-1],packet(a0,b0,False,True),
                packet(a1,b0),packet(ar,b0),packet(a0,b0,False,False)]
        desired=[(i,f,b),(i,f,b),(j,g,d),(i,f,b),(i,f,a),(A,0,0)]
        # Exact grammar recognizer reads status and event independently. Not a model input.
        actual=[]
        for text in combos:
            done=[]
            for clause in text:
                toks=re.findall('[a-z]+',clause)
                if 'confirmed' in toks:done.append(parse(clause,p,o))
            assert len(done)<=1
            actual.append(done[0] if done else (A,0,0))
        assert actual==desired
        ts=[];es=[];os=[];ss=[];ys=[];ops=[]
        for strings,act in zip(combos,desired):
            t=[];e=[];obj=[];side=[]
            for h,cl in enumerate(strings):
                words=re.findall('[a-z]+|[:,.;]',cl)+[';']
                for w in words:
                    t.append(TOK.get(w,1 if w in p or w in o else 2))
                    e.append(p.index(w) if w in p else P)
                    obj.append(o.index(w) if w in o else A)
                    side.append(h)
            pad=T-len(t);assert pad>=0
            ts.append(t+[0]*pad);es.append(e+[P]*pad);os.append(obj+[A]*pad);ss.append(side+[2]*pad)
            new=[v.copy() for v in state]
            if act[0]<A:new[act[0]][act[1]]=act[2]
            ys.append(new);ops.append(act)
        for dest,src in zip(rows,(ts,es,os,ss,state,ys,ops)):dest.append(src)
    return tuple(torch.tensor(x,dtype=torch.uint8) for x in rows)

def flat(p):
    t,e,o,c,s,y,d=p
    return *(a.flatten(0,1) for a in (t,e,o,c)),s[:,None].expand(-1,V,-1,-1).flatten(0,1),y.flatten(0,1),d.flatten(0,1)

class Operator(Semantic):
    def __init__(self,arm):
        super().__init__('attention_roles' if arm.startswith('attention') else 'local_roles')
        self.contract=arm
        self.tokens=nn.Embedding(len(TOK),D,padding_idx=0)
        self.position=nn.Parameter(torch.zeros(T,D))
        # Predict context-dependent factuality/custody/ownership using a
        # common head. In clause mode it is applied per observable boundary.
    def forward(self,t,e,o,side):
        t,e,o=t.long(),e.long(),o.long()
        mask=t!=0
        ty=torch.where(e<P,1,torch.where(o<A,2,0))
        x=(self.tokens(t)+self.position+self.types(ty))*mask[...,None]
        if self.arm=='attention_roles':
            h=self.seq(x,x,x,key_padding_mask=~mask,need_weights=False)[0]
            h=h+self.post(h)
        else:h=self.seq(x.transpose(1,2)).transpose(1,2)
        h=self.norm(x+h)
        dest=self.dest(h).squeeze(-1);item=self.item(h).squeeze(-1)
        # A punctuation group is not an event parse or a fact label.
        def tuple_scores(m):
            op=self.op((h*m[...,None]).sum(1)/m.sum(1,keepdim=True).clamp_min(1))
            p=(e[...,None]==torch.arange(P,device=t.device))&m[...,None]
            q=(o[...,None]==torch.arange(A,device=t.device))&m[...,None]
            d=dest[...,None].masked_fill(~p,-1e4).amax(1)
            a=item[...,None].masked_fill(~q,-1e4).amax(1)
            score=a[:,:,None,None]+op[:,None,:2,None]+d[:,None,None]
            return score.flatten(1)-op[:,2,None]
        if self.contract.endswith('clause'):
            real=torch.maximum(tuple_scores(mask&(side==0)),tuple_scores(mask&(side==1)))
        else:real=tuple_scores(mask)
        return torch.cat([real,real.new_zeros((len(real),1))],1)

@torch.inference_mode()
def evaluate(m,d):
    oks=[];hybrid=[];collateral=[]
    for packet in zip(*(p.split(48) for p in d)):
        t,e,o,z,old,y,g=flat(packet)
        logits=m(t,e,o,z)
        updated=choose(logits,old)
        oks.append((updated==y).all(dim=(-1,-2)).reshape(-1,V))
        edits=updated!=old
        collateral.append((edits&(old==y)).any(dim=(-1,-2)).reshape(-1,V))
        # Compare selected object with the observed clauses' person pairs.
        k=logits.argmax(-1);addr=k//(2*P);recipient=k%P
        source=torch.arange(2,device=k.device)[None,None,:]
        cm=source==z[...,None]
        in_obj=((o==addr[:,None])[...,None]&cm).any(1)
        in_entity=((e==recipient[:,None])[...,None]&cm).any(1)
        hybrid.append(((k<A*2*P)&~(in_obj&in_entity).any(-1)).reshape(-1,V))
    a=torch.cat(oks);h=torch.cat(hybrid);c=torch.cat(collateral)
    return dict(strict=int(a.all(1).sum()),n=len(a),views=a.sum(0).tolist(),
        false_writes_by_view=c.sum(0).tolist(),cross_clause_tuple_by_view=h.sum(0).tolist(),
        assertion_swap_pair=int(a[:,[0,2]].all(1).sum()),equivalent_pair=int(a[:,[0,3]].all(1).sum()))

@torch.inference_mode()
def bench(m,d):
    t,e,o,z,s,_,_=d;out={}
    for b in (1,32,128):
        x=tuple(q[:b,0].contiguous() for q in (t,e,o,z))
        def f():return choose(m(*x),s[:b])
        for _ in range(9):f()
        torch.cuda.synchronize();rec=[]
        for _ in range(9):
            start=time.perf_counter()
            for __ in range(16):f()
            torch.cuda.synchronize();rec.append((time.perf_counter()-start)*62.5)
        out[str(b)]={'median_ms':statistics.median(rec),'samples_ms':rec}
    return out

def audit():
    params={}
    for name in PANELS:
        d=fixtures(512,920,name)
        t,e,o,z,s,y,g=flat(d)
        ix=(g[:,0]*2+g[:,1]).long()*P+g[:,2]
        # no-op encodings in generator use (A,0,0)
        assert torch.equal(choose(F.one_hot(ix,A*2*P+1).float(),s),y)
        assert (d[-1][:,0]==d[-1][:,1]).all() and (d[-1][:,0]==d[-1][:,3]).all()
        assert (d[-1][:,0,0]!=d[-1][:,2,0]).all()
        assert (d[-1][:,0,2]!=d[-1][:,4,2]).all()
        assert torch.equal(d[-2][:,-1],d[-3])
        sort=lambda a:a.sort(-1).values
        assert torch.equal(sort(d[0][:,0]),sort(d[0][:,1])) and torch.equal(sort(d[0][:,0]),sort(d[0][:,2]))
    d=fixtures(16,61,'train')
    t,e,o,z,s,y,g=flat(d)
    for arm in ARMS:
        m=Operator(arm);v=m(t,e,o,z);loss(v,s,y).backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())
        params[arm]=sum(x.numel() for x in m.parameters())
    return dict(independently_parsed_views=len(PANELS)*512*V,params=params,unchanged_writer=True,
                paired_bag_preserving_assertion_swap=True)

def run(log=print):
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    test={x:tuple(p.cuda() for p in fixtures(N,51007,x)) for x in PANELS}
    rows=[]
    for i,seed in enumerate(SEEDS):
        train=tuple(x.cuda() for x in fixtures(B*STEPS,seed+31,'train'))
        for a in ARMS[i:]+ARMS[:i]:
            torch.manual_seed(seed);m=Operator(a).cuda();opt=torch.optim.AdamW(m.parameters(),lr=.003)
            for p in zip(*(x.split(B) for x in train)):
                t,e,o,z,s,y,_=flat(p)
                score=m(t,e,o,z); l=loss(score,s,y)
                opt.zero_grad(set_to_none=True);l.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
            m.eval();result={k:evaluate(m,v) for k,v in test.items()}
            rows.append(dict(arm=a,seed=seed,metrics=result,timing=bench(m,test['held_frame_plus_transfer'])))
            log(json.dumps(dict(arm=a,seed=seed,completed=len(rows),strict=result['held_frame_plus_transfer']['strict'])))
    return dict(protocol='COG-SEMANTIC-002',rows=rows,n=N,steps=STEPS,batch=B,torch=str(torch.__version__),gpu=torch.cuda.get_device_name())

if __name__=='__main__':
    torch.set_num_threads(1);print(json.dumps(audit(),indent=2))
