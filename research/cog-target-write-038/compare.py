"""Compare frozen nine-pass models and continued 18-pass COG on identical families."""
from diagnose import P, old, model, torch, np, data, F, S, save
from concurrent.futures import ProcessPoolExecutor

@torch.inference_mode()
def predict(m, panel):
    m.eval()
    x,y,q=panel
    out=[]
    for inputs,labels in ((x,y),data.swap(x,y,q)):
        preds=[]
        for i in range(0,len(x),32):
            xx=torch.from_numpy(inputs[i:i+32])
            yy=torch.from_numpy(labels[i:i+32])
            h,_=m.features(xx)
            preds.append(F.linear(h[yy!=-100],m.parent.core.emb.weight).argmax(-1).reshape(-1,4).numpy())
        out.append(np.concatenate(preds))
        out.append(labels[labels!=-100].reshape(-1,4))
    p,t,p2,t2=out
    affected=t!=t2
    paired=((~affected)|((p==t)&(p2==t2))).all(1)
    absent=~(p[:,:,None]==t[:,None,:]).any(-1)
    stable=(affected|(p==p2)).all(1)
    summary=dict(n=len(x),paired=int(paired.sum()),strict=int(((p==t)&(p2==t2)).all(1).sum()),errors=int((p!=t).sum()),absent=int(absent.sum()),stable=int(stable.sum()))
    return dict(p=p,t=t,p2=p2,t2=t2,paired=paired),summary

def run(job):
    seed,arm=job
    torch.set_num_threads(1)
    if arm=='GQA9':
        m,_=old.build(96,'GQA',seed)
        m.load_state_dict(torch.load(old.root/f'g{seed}'/'checkpoint.pt',weights_only=True)['weights'])
    else:
        m,_=model(seed,24,32 if arm=='HH18' else 8)
        if arm=='HH18':m.load_state_dict(torch.load(P/f'baseline18-{seed}.pt',weights_only=True))
    summary={}
    for label,panel in [('fresh',data.build(3000,388181)),('audit',data.load('audit'))]:
        arrays,summary[label]=predict(m,panel)
        np.savez_compressed(P/f'pred-{arm}-{seed}-{label}.npz',**arrays)
    save(f'eval-{arm}-{seed}.json',summary)

if __name__=='__main__':
    import sys
    with ProcessPoolExecutor(3) as ex:
        list(ex.map(run,[(seed,arm) for arm in sys.argv[1:] for seed in S]))
