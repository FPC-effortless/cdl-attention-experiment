"""Original retrieval checkpoints. Test reconstruction conditioned on which owner was queried."""
from scale037 import *
@torch.inference_mode()
def run(seed):
    torch.set_num_threads(1);m,_=model(seed,24,8);m.eval()
    audit=data.load('audit');reference=np.load(root/'audit'/f'96-HH-{seed}.npz');x,y,q=[a[:384] for a in audit]
    cases={'native':(), 'isolated':('all',), 'isolated_matrix':('bg',), 'isolated_slots':('slot',),'isolated_recurrent':('r',),'isolated_local':('local',),'isolated_both_banks':('bg','slot'),
           'zero_matrix':('zero_bg',),'zero_slots':('zero_slot',),'zero_recurrent':('zero_r',),'zero_banks':('zero_bg','zero_slot')}
    report={};extras=[]
    for name,fields in cases.items():
        outputs=[]
        for off in range(0,len(x),32):
            xx=torch.from_numpy(x[off:off+32]);length=len(xx)
            full=xx.repeat_interleave(4,dim=0);ix=torch.arange(len(full));owner=ix%4;qi=torch.from_numpy(q[off:off+32]).flatten()
            isolated=full[:,:8].clone();mask=torch.arange(8)[None,:]//2!=owner[:,None];isolated[mask]=0
            _,st=m.features(full[:,:8]);_,don=m.features(isolated)
            layers=[]
            for (r,b),(rr,bb) in zip(st[0],don[0]):
                def pick(f,a,v):
                    if 'all' in fields or f in fields:return v
                    if 'zero_'+f in fields:return torch.zeros_like(a)
                    return a
                layers.append((pick('r',r,rr),torch.cat((pick('slot',b[:,:8],bb[:,:8]),pick('bg',b[:,8:],bb[:,8:])),1)))
            h,_=m.features(full[:,8:],(layers,don[1] if 'all' in fields or 'local' in fields else st[1]))
            z=F.linear(h[ix,qi-8],m.parent.core.emb.weight);pred=z.argmax(-1);vals=full[:,1:8:2];target=vals[ix,owner];ranked=vals[ix,z.gather(1,vals).argmax(1)]
            outputs.extend(pred.tolist())
            if name=='native':
                assert np.array_equal(pred.reshape(length,4).gather(1,torch.from_numpy(np.argsort(q[off:off+32],axis=1))).numpy(),reference['before'][off:off+length])
                extras.extend(torch.stack((target,ranked,(~(vals==pred[:,None]).any(1)).long()),1).tolist())
        report[name]=outputs
    write(f'replay-{seed}.json',dict(extra=extras,predictions=report))
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,S))
