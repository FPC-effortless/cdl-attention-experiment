from pathlib import Path
import sys,inspect,types,textwrap,json,itertools
from concurrent.futures import ProcessPoolExecutor
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'cog-width-prose-036'))
from width import torch,np,nn,F,base,SEEDS,read,jobs,s,make_rows,change,training,panels033,MARKS
from checkpoint035 import rebuild
OLD=P.parent/'cog-directive-scope-035';PRE=P.parent/'cog-width-prose-036'
def save(f,d):(P/f).write_text(json.dumps(d,separators=(',',':')))
def build(seed,family,payload):
    m=base(seed) if family==33 else rebuild(OLD/f'COG035-{seed}.pt','selective')
    layers=(m if family==33 else m.parent).m.parent.core.blocks
    m.requires_grad_(False);torch.manual_seed(seed+38190)
    for l in layers:
        if payload!=8:
            f=type(l).forward;src=textwrap.dedent(inspect.getsource(f))
            src=src.replace('32),8) if state','32),self.payload.out_features) if state').replace(',32,8) if state',',32,self.payload.out_features) if state')
            src=src.replace('bank[:,:8],bank[:,8:]','bank[:,:8,:8],bank[:,8:]').replace('s[:,:8],s[:,8:]','s[:,:8,:8],s[:,8:]')
            src=src.replace('msg=(a.unsqueeze(-1)*seq).sum(-2)*(rd+w)+mb','msg=F.pad((a.unsqueeze(-1)*seq).sum(-2)*(rd+w),(0,self.payload.out_features-8))+mb')
            src=src.replace('msg=msg*(rd+w)+mb','msg=F.pad(msg*(rd+w),(0,self.payload.out_features-8))+mb')
            src=src.replace('torch.cat((ns,nb),1)','torch.cat((F.pad(ns,(0,self.payload.out_features-8)),nb),1)')
            env=dict(f.__globals__);exec(src,env);l.__class__=type('WideDelta',(type(l),),{'forward':env['forward']})
            v=nn.Linear(l.payload.in_features,payload);d=nn.Linear(payload,l.direct.out_features)
            with torch.no_grad():
                v.weight.mul_(.05);v.bias.zero_();v.weight[:8].copy_(l.payload.weight);v.bias[:8].copy_(l.payload.bias)
                d.weight.zero_();d.weight[:,:8].copy_(l.direct.weight);d.bias.copy_(l.direct.bias)
            l.payload=v;l.direct=d
        for mod in (l.payload,l.direct):mod.requires_grad_(True)
    return m.eval()
def examples(seed):
    ds=read(PRE/'fresh.json')+read(OLD/'last-panel.json')+read(OLD/'confirm.json');reserved={panels033.key(w) for w,n,p in ds};names={v for _,n,_ in ds for v in n}
    rng=np.random.default_rng(seed+38800);out=[]
    for w,n,*_ in training(seed+38800):
        if panels033.key(w) in reserved or names.intersection(n):continue
        p=panels033.words(rng,7,'first');mk=MARKS[len(out)%len(MARKS)];out.append([(change(t,mk),y) for t,y in make_rows(w,n,p,int(rng.integers(2)),'match','far')])
        if len(out)==128:break
    assert len(out)==128;return out
@torch.inference_mode()
def evaluate(m,ds):
    out={}
    for marker in (*MARKS,'Weather report'):
        pred=np.zeros((len(ds),2,2,4),np.int64);gold=pred.copy();absent=np.zeros_like(pred,bool)
        for x,field in jobs(ds,marker,'ordinary'):
            wi,sr,r,ow,im,y=field;choose=im==0
            if not choose.any():continue
            x=x[choose];idx=tuple(a[choose] for a in (wi,sr,r,ow));z=m(x)[:,-1].argmax(1)
            pred[idx]=z.numpy();gold[idx]=y[choose];absent[idx]=~((x==z[:,None])&(x>=48)&(x<=51)).any(1).numpy()
        ok=pred==gold;other=(pred[...,None]==gold[...,None,:]).any(-1)&~ok
        out[marker]=np.stack((ok.sum((1,2,3)),other.sum((1,2,3)),absent.sum((1,2,3)),ok[...,0].all(2).sum(1),ok.all((1,2,3))),1).tolist()
    return out
def run(job):
    seed,family,payload=job;torch.set_num_threads(1);m=build(seed,family,payload);seq=examples(seed);pars=[p for p in m.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(pars,lr=.0005,weight_decay=.001);out={};x=s.old.ids([seq[0][0][0]])
    with torch.no_grad():
        orig=build(seed,family,8);out['initial_error']=(orig(x)-m(x)).abs().max().item();assert out['initial_error']<.001
        if payload==8:out['frozen']=evaluate(m,read(PRE/'fresh.json'))
    for batch in seq:
        x=s.old.ids([t for t,y in batch]);y=torch.tensor([y for t,y in batch]);loss=F.cross_entropy(m(x)[:,-1],y);opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(pars,1.);opt.step()
    out['primary']=evaluate(m,read(PRE/'fresh.json'));out['repeat']=evaluate(m,read(OLD/'last-panel.json'))
    with torch.no_grad():
        z=m(x);u,state=m(x[:,:45],carry=True);zz=m(x[:,45:],state=state);out['chunk_error']=(zz-z[:,45:]).abs().max().item();assert out['chunk_error']<.002
    torch.save({k:v for k,v in m.named_parameters() if v.requires_grad},P/f'byte-{seed}-{family}-{payload}.pt')
    save(f'byte-{seed}-{family}-{payload}.json',out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:
        for f,p in itertools.product((35,33),(32,8)):list(ex.map(run,[(s,f,p) for s in SEEDS]))
