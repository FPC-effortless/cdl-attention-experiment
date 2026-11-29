"""Test native recurrent context in the first-layer background write at fixed state size."""
from search22 import *
from model import CogLayer,D,hard,scan,delta
class ContextWrite(CogLayer):
    def forward(self,h,ax,payload_map,state=None,side=None):
        typ,key,val=ax
        a=hard(key.softmax(-1));role=hard(typ.softmax(-1))
        w=role[...,1:2]+role[...,3:4];rd=role[...,2:3];gate=w*a
        u=self.norm(h);z,g=self.inp(u).chunk(2,-1)
        g=.5+.49*g.sigmoid()
        g=g.unflatten(-1,(D//2,2)).mean(-1,keepdim=True).expand(*g.shape[:-1],D//2,2).flatten(-2)
        r,rs=scan(z.tanh(),g,None if state is None else state[0])
        bank=h.new_zeros(h.size(0),32,8) if state is None else state[1]
        slot,bg=bank[:,:8],bank[:,8:]
        payload=payload_map(val.softmax(-1)).tanh()
        v=payload*role[...,1:2]
        zz=v.unsqueeze(-2).expand(-1,-1,8,-1);aa=(1-gate).unsqueeze(-1).expand_as(zz)
        if self.training:
            seq,ns=scan(zz.flatten(-2),aa.flatten(-2),slot.flatten(-2))
            seq=seq.unflatten(-1,(8,8));ns=ns.unflatten(-1,(8,8))
        else:
            _,t=h.shape[:2]
            idx=((torch.arange(t,device=h.device)[None,:,None]+1)*gate.long()).cummax(1).values
            seq=torch.cat((slot[:,None],zz),1).gather(1,idx[...,None].expand(-1,-1,-1,8))
            ns=seq[:,-1].clone()
        write_input=u+self.alpha*r if self.alpha else u
        k=F.normalize(self.address(write_input)[...,8:],dim=-1)
        q=F.normalize(self.readaddr(u)[...,8:],dim=-1)
        gain=self.write(write_input).squeeze(-1).sigmoid().square()*role[...,0]
        mb,nb=delta(k,self.payload(write_input).tanh(),q,gain,bg)
        msg=(a.unsqueeze(-1)*seq).sum(-2)*(rd+w)+mb*role[...,0:1]
        out=r+self.combine(u+r).sigmoid()*self.direct(msg)
        if side is not None:out=out+side
        h=h+self.out(out);h=h+self.ff(self.norm2(h))
        return h,(rs,torch.cat((ns,nb),1))
def patch(m,alpha):
    l=m.parent.core.blocks[0];l.__class__=ContextWrite;l.alpha=alpha
    return m
def run(job):
    seed,start,alpha=job;m=model(seed,start).eval();x=s.old.ids([render(worlds(1,np.random.default_rng(99))[0],s.NAMES,'facts','File')[0][0]])
    with torch.no_grad():
        base=m(x);patch(m,0);assert torch.equal(base,m(x))
        patch(m,alpha);z=m(x);_,st=m(x[:,:43],carry=True)
        err=(m(x[:,43:],state=st)-z[:,43:]).abs().max().item();assert err<.002
    m.train();rng=np.random.default_rng(22401+seed)
    opt=torch.optim.AdamW(m.parameters(),lr=.00035,betas=(.9,.95))
    for i in range(256):
        w=worlds(1,rng)[0];roster=names(rng) if rng.random()<.6 else s.NAMES
        k=rng.random();load='none' if k<.2 else 'facts'
        roles=('none','none') if k<.1 else ('File','Tale')
        groups=[render(w,roster,load,role) for role in roles]
        rows=sum([g*(4//len(g)) for g in groups],[])
        z,y=s.old.forward(m,rows);loss=F.cross_entropy(z,y)
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    tag=f'ctx-{seed}-{start}-{alpha}';torch.save(m.state_dict(),ROOT/(tag+'.pt'))
    out={'error':err,'audit':{},'dev':[]}
    for n,roster in [('dev_known',s.NAMES),('dev_new',s.DEV_NAMES)]:
        out['dev'].append(metric(assess(m,worlds(48,np.random.default_rng(22004)),roster,('facts',),('File','Tale'))))
    for n,roster in [('familiar',s.NAMES),('fresh',FRESH)]:
        out['audit'][n]=assess(m,worlds(128,np.random.default_rng(22301)),roster,('none','facts'),('none','File','Tale'))
    out['historical']=s.assess(m,seed,True,True)
    (ROOT/(tag+'.json')).write_text(json.dumps(out,separators=(',',':')))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(6) as ex:list(ex.map(run,itertools.product(SEEDS,('owner','revision'),(0,.5,2))))
