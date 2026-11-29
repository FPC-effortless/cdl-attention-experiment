"""Within-trace first-eight-token delta updates. Persist native recurrent, slot and local states."""
from scale037 import *
@torch.inference_mode()
def run(seed):
    torch.set_num_threads(1);m,_=model(seed,24,8);m.eval();x,y,q=data.build(384,379111);out={}
    env=type(m.parent.core.blocks[0]).forward.__globals__;native=env['delta']
    for off in range(0,len(x),24):
        full=torch.from_numpy(x[off:off+24]).repeat_interleave(4,0);ix=torch.arange(len(full));owner=ix%4
        at=torch.from_numpy(q[off:off+24]).flatten();states=[];query=[]
        def capture(k,v,q,g,b):
            states.append((k,v,g,b));return native(k,v,q,g,b)
        def readq(k,v,q,g,b):
            query.append(q[ix,at-8]);return native(k,v,q,g,b)
        try:
            env['delta']=capture;_,st=m.features(full[:,:8]);env['delta']=readq;m.features(full[:,8:],st)
        finally:env['delta']=native
        for arm in ('native','omit_other','omit_later','omit_earlier','omit_other_value','omit_other_key','protect_query','shuffled_query'):
            layers=[]
            for n,((r,b),(key,val,g,b0)) in enumerate(zip(st[0],states)):
                bank=b0;qq=query[n] if arm!='shuffled_query' else query[n].roll(4,0)
                for i in range(8):
                    k=key[:,i];v=val[:,i];strength=g[:,i];other=owner!=(i//2)
                    if arm.startswith('omit'):
                        active={'omit_other':other,'omit_earlier':owner>i//2,'omit_later':owner<i//2,'omit_other_value':other&(i%2==1),'omit_other_key':other&(i%2==0)}[arm]
                        strength=strength.masked_fill(active,0.)
                    direction=k
                    if arm in ('protect_query','shuffled_query'):
                        direction=k-other[:,None]*(k*qq).sum(1,keepdim=True)*qq
                    residual=v-(k[:,None]@bank).squeeze(1);bank=bank+direction[:,:,None]*(strength[:,None]*residual)[:,None,:]
                if arm=='native':assert (bank-b[:,8:]).abs().max()<1e-4
                layers.append((r,torch.cat((b[:,:8],bank),1)))
            h,_=m.features(full[:,8:],(layers,st[1]));pred=F.linear(h[ix,at-8],m.parent.core.emb.weight).argmax(1)
            out.setdefault(arm,[]).extend(torch.stack((full[ix,2*owner+1],pred,(~(pred[:,None]==full[:,1:8:2]).any(1)).long()),1).tolist())
    write(f'writes-{seed}.json',out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,S))
