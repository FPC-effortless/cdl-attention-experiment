from experiment import *
from model import D

def random_functions(rng,n,hop):
    xs=[];ms=[];ys=[];qs=[]
    for _ in range(n):
        m=rng.integers(0,8,8)
        while len(set(m))==8:m=rng.integers(0,8,8)
        order=rng.permutation(8);q=int(rng.integers(8));x=[94]
        for j in order:x.extend([65+j,62,65+m[j],59])
        x.extend([63,65+q,48+hop,61]);y=q
        for _ in range(hop):y=m[y]
        xs.append(x);ms.append(m);ys.append(y);qs.append(q)
    return tuple(torch.tensor(np.array(z),dtype=torch.long) for z in (xs,ms,ys,qs))

# Original LR-001 operator exactly, reusing original state and source local trunk.
def continuous(m,x,depths):
    logits,state,h=m(x,features=True);h=h[:,-1:];out={0:logits[:,-1].argmax(-1)-65}
    ctx=m.core.emb(x[:,-5:-1]).flatten(1)[:,None]
    for r in range(1,max(depths)+1):
        loc=m.local; q=loc.trunk(torch.cat([ctx,h],-1));k=loc.key(q);v=loc.val(q);ty=loc.typ(q);ax=(ty,loc.keyhead(k),loc.valhead(v));p=ty.softmax(-1);h=h+loc.out(torch.cat([k*p[...,1:].sum(-1,keepdim=True),v*p[...,1:2]],-1))
        for i,l in enumerate(m.core.blocks):
            side=None
            if m.with_side:side,_=m.sides[i](h,state[2][i])
            h,_=l(h,ax,m.payload_map[i],state[0][i],side)
        h=m.core.norm(h);out[r]=F.linear(h[:,0],m.core.emb.weight).argmax(-1)-65
    return out

@torch.no_grad()
def main(kind):
    m=make(kind);m.load_state_dict(torch.load(ROOT/f'{kind}_aux.pt',weights_only=True));m.eval();rows=[];summ=[]
    for hop in range(1,8):
        rng=np.random.default_rng(90120261129+hop);hr=[]
        for b in range(8):
            x,mp,y,q=random_functions(rng,64,hop);out,ax,ss=native(m,x);p=typed(m,ax,ss,[hop]);slot=ss[0][1][:,:8];ql=ax[1][:,-1].argmax(-1);ini=F.one_hot(ql,8).float();prob={};T=m.payload_probe[0](slot)
            for temp in (1.,.25,.1):
                M=(T/temp).softmax(-1);z=ini[:,None]
                for _ in range(hop):z=z@M
                prob['soft'+str(temp)]=z[:,0].argmax(-1)
            c=continuous(m,x,[0,1,4]);mem=T.argmax(-1);r=dict(target=y,typed=p[hop],direct=out.argmax(-1)-65,raw_loop_0=c[0],raw_loop_1=c[1],raw_loop_4=c[4],bank_exact=(mem==mp).all(-1),**prob)
            for j in range(len(x)):hr.append(dict(hop=hop,episode=b*64+j,**{k:int(v[j]) for k,v in r.items()}))
        s=dict(hop=hop,n=len(hr),bank_exact=sum(a['bank_exact'] for a in hr));s.update({k:sum(a[k]==a['target'] for a in hr) for k in hr[0] if k not in ('hop','episode','target','bank_exact')});rows.extend(hr);summ.append(s);print(kind,s,flush=True)
    (ROOT/f'{kind}_extension.json').write_text(json.dumps(summ,indent=2));(ROOT/f'{kind}_extension_predictions.json').write_text(json.dumps(rows))
if __name__=='__main__':main(sys.argv[1])
