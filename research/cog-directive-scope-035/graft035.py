"""Recombine five digit updates, then exchange only matrix state at the start of the question."""
from scope035 import *
@torch.inference_mode()
def run(seed):
    torch.set_num_threads(1);m=base(seed);native=reg.delta;worlds=read(HERE/'confirm.json');out={}
    for mk in ('Desk','Local file','Daily memo'):
        rows=[]
        for wi,(w,n,p) in enumerate(worlds):
            for src in (0,1):
                for j,(t,y) in enumerate(make_rows(w,n,p,src,'match','far')):
                    pre,que=t.split('What code for ');rows.append((pre,change(pre,mk),'What code for '+que,y))
        flags=defaultdict(list)
        for a in range(0,len(rows),48):
            chunk=rows[a:a+48];clean,bad,question,ys=zip(*chunk);ys=torch.tensor(ys)
            assert len(set(map(len,clean)))==len(set(map(len,bad)))==len(set(map(len,question)))==1
            x=s.old.ids(clean);xx=s.old.ids(bad);z=s.old.ids(question);ix=torch.arange(len(chunk))[:,None]
            def inds(prompts):return torch.tensor([[i for i,b in enumerate(t) if b in '0123'] for t in prompts])
            ci=inds(clean);bi=inds(bad);hold={}
            def save(k,v,q,g,b):
                hold['updates']=[u[ix,ci] for u in (k,v,g)]
                msg,end=native(k,v,q,g,b);hold['bank']=end;return msg,end
            def replace(k,v,q,g,b):
                us=[k.clone(),v.clone(),g.clone()]
                for i in which:us[i][ix,bi]=hold['updates'][i]
                return native(us[0],us[1],q,us[2],b)
            def flags_for(tag,st):
                pred=m(z,state=st)[:,-1].argmax(1)
                flags[tag].extend((pred==ys).tolist())
            try:
                reg.delta=save;_,sc=m(x,carry=True);reg.delta=native;flags_for('clean',sc)
                _,sb=m(xx,carry=True);flags_for('native',sb)
                reg.delta=lambda k,v,q,g,b:native(k,v,q,g,hold['bank'])
                flags_for('matrix',sb);reg.delta=native
                for tag,which in [('gain',[2]),('keyvalue',[0,1]),('allfive',[0,1,2])]:
                    reg.delta=replace;_,st=m(xx,carry=True);reg.delta=native;flags_for(tag,st)
            finally:reg.delta=native
        res={}
        for tag,x in flags.items():
            ar=np.array(x).reshape(-1,2,2,4)
            res[tag]=np.stack((ar[...,0].all(2).sum(1),ar.all((1,2,3))),1).tolist()
        out[mk]=res;store(f'graft-{seed}.json',out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,SEEDS))
