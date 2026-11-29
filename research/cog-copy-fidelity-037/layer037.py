"""Layerwise donor transplants plus a value-only counterfactual with all other keys present."""
from scale037 import *
@torch.inference_mode()
def run(seed):
    torch.set_num_threads(1);m,_=model(seed,24,8);m.eval();x,y,q=data.build(384,379111)
    opts={'native':('alone',()),'only_b0':('alone',('b0',)),'only_b1':('alone',('b1',)),'both_matrices':('alone',('b0','b1')),'r0':('alone',('r0',)),'r1':('alone',('r1',)),
          'all_others_same_value':('repeat',('b0','b1')),'other_values_zero':('novals',('b0','b1')),'other_keys_zero':('nokeys',('b0','b1'))}
    out={}
    for tag,(mode,fields) in opts.items():
        vals=[]
        for j in range(0,len(x),32):
            xx=torch.from_numpy(x[j:j+32]).repeat_interleave(4,0);ix=torch.arange(len(xx));o=ix%4;qi=torch.from_numpy(q[j:j+32]).flatten()
            head=xx[:,:8].clone();unrelated=(torch.arange(8)[None,:]//2)!=o[:,None];even=torch.arange(8)%2==0;target=xx[ix,2*o+1]
            if mode=='alone':head[unrelated]=0
            elif mode=='repeat':head[:,1::2]=target[:,None]
            elif mode=='novals':head[unrelated&~even]=0
            elif mode=='nokeys':head[unrelated&even]=0
            _,st=m.features(xx[:,:8]);_,don=m.features(head)
            layers=[]
            for i,((r,b),(rr,bb)) in enumerate(zip(st[0],don[0])):
                layers.append((rr if 'r'+str(i) in fields else r,torch.cat((b[:,:8],bb[:,8:] if 'b'+str(i) in fields else b[:,8:]),1)))
            h,_=m.features(xx[:,8:],(layers,st[1]));z=F.linear(h[ix,qi-8],m.parent.core.emb.weight);pred=z.argmax(1)
            vals.extend(torch.stack((target,pred,(~(pred[:,None]==xx[:,1:8:2]).any(1)).long()),1).tolist())
        out[tag]=vals
    write(f'layer-{seed}.json',out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,S))
