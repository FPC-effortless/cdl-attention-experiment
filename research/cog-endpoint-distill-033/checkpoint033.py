"""Build the inference architecture from a single tensor checkpoint per seed."""
from guard033 import Guard,RegisterAwareLayer,Boundary,ROOT,SEEDS,nn,torch,json
from integrated import WholeCOG
from study031 import install
def load_checkpoint(path):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    obj=Guard.__new__(Guard);nn.Module.__init__(obj);obj.m=WholeCOG('SS_native_native',ck['seed'])
    parent=obj.m.parent;l=parent.core.blocks[0]
    l.__class__=RegisterAwareLayer
    l.alpha=2.;l.hold=1;l.compare=1;l.sparse=0;l.signed=True;l.accumulate=True;l.prefix_weight=2.;l.adaptive=False
    l.encoder=nn.Linear(128,16,bias=False);l.load_key=nn.Linear(128,1);l.sample_match=nn.Linear(128,1);l.linear_match=nn.Linear(32,1)
    for k in ('strength','conf_scale','conf_threshold'):setattr(l,k,nn.Parameter(torch.zeros(())))
    l.register_buffer('expansion',torch.zeros(24,48))
    l.guard_head=Boundary(ck['context']);l.guard_threshold=ck['threshold'];l.guard_similarity=ck['similarity']
    obj.load_state_dict(ck['weights'],strict=True)
    def mark_bytes(mod,args):
        x=args[0];last=args[2] if len(args)>2 else None
        before=torch.cat((torch.zeros_like(x[:,:1]) if last is None else last[:,-1:],x[:,:-1]),1)
        def alpha(a):return ((a>=65)&(a<=90))|((a>=97)&(a<=122))
        l.letters=alpha(x);l.edges=(alpha(before)&~l.letters).unsqueeze(-1);l.raw=parent.core.emb(x)
        l.clause_end=(x==46)|(x==33)|(x==63)|(x==10)
    parent.local.register_forward_pre_hook(mark_bytes)
    install(obj.m,ck['scope'],.5,0)
    return obj.eval()
@torch.inference_mode()
def export():
    from fit033 import s,make_rows,change
    torch.set_num_threads(1)
    base=json.loads((ROOT/'bchoice.json').read_text())['best'];_,ctx,_,thr=base.split('_')
    sim=float(json.loads((ROOT/'cal-choice.json').read_text())['best'].split(':')[1])
    report={}
    ds=json.loads((ROOT/'third-panel.json').read_text())[:3]
    for seed in SEEDS:
        orig=Guard(seed,base,sim).eval();f=ROOT/f'COG033-{seed}.pt'
        scope=torch.load(ROOT.parent/'cog-scoped-write-031'/f'scope-{seed}.pt',weights_only=True)
        torch.save(dict(seed=seed,context=int(ctx),threshold=float(thr),similarity=sim,weights=orig.state_dict(),scope=scope),f)
        m=load_checkpoint(f);err=0.
        for w,n,p in ds:
            for label in ('Log','Note','Memo','New fact'):
                text=change(make_rows(w,n,p,0,'match','far')[0][0],label);x=s.old.ids([text])
                a=orig(x);b=m(x);_,st=m(x[:,:49],carry=True);err=max(err,float((a-b).abs().max()),float((a[:,49:]-m(x[:,49:],state=st)).abs().max()))
        assert err<.002;report[seed]={'max_logit_error':err,'bytes':f.stat().st_size,'parameters':sum(v.numel() for v in m.parameters()),'detector_parameters':sum(v.numel() for v in m.m.parent.core.blocks[0].guard_head.parameters())}
    (ROOT/'verification.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':export()
