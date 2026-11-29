"""COG-038 retrieval reference, a warm-started native HH with 24 addresses and payload 32."""
import sys
from pathlib import Path
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'cog-target-write-038'))
from diagnose import old,torch,np,data,S,ProcessPoolExecutor
from compare import predict
import json
def save(name,obj):(P/name).write_text(json.dumps(obj))
def model(seed,*unused):
    m,_=old.build(96,'GQA',seed)
    ck=torch.load(old.root/f'g{seed}'/'checkpoint.pt',weights_only=True)
    m.load_state_dict(ck['weights'])
    opt=torch.optim.AdamW(m.parameters(),lr=.0005)
    opt.load_state_dict(ck['optimizer'])
    return m,opt
from pathlib import Path
import hashlib,os,time
ADDRESS=24
PAYLOAD=32
RATE=.0005
CLIP=1.
def run(seed):
    torch.set_num_threads(int(os.environ.get('COG038_THREADS','2')))
    m,opt=model(seed,ADDRESS,PAYLOAD);X=np.load(old.root/'trainx.npy',mmap_mode='r');Y=np.load(old.root/'trainy.npy',mmap_mode='r')
    for g in opt.param_groups:g['lr']=RATE
    ck=P/f'epoch-state-{seed}.pt';history={}
    if ck.exists():
        d=torch.load(ck,weights_only=True,map_location='cpu');m.load_state_dict(d['weights']);opt.load_state_dict(d['optimizer']);history=d['history']
    dev=data.build(512,388140)
    for ep in range(10+len(history),19):
        start=time.monotonic();perm=np.random.default_rng(seed+77191+ep-1).permutation(len(X));clipped=0;loss=0.
        for j in range(0,len(X),128):
            indices=perm[j:j+128];m.train();opt.zero_grad(set_to_none=True);l=m.query_loss(torch.from_numpy(X[indices]),torch.from_numpy(Y[indices]));l.backward();clipped+=int(torch.nn.utils.clip_grad_norm_(m.parameters(),CLIP)>CLIP);opt.step();loss+=float(l.detach())*len(indices)
        history[str(ep)]=dict(epoch=ep,clipped=clipped,train_loss=loss/len(X),dev=old.eval_model(m,dev),seconds=time.monotonic()-start)
        temp=ck.with_suffix('.tmp');torch.save(dict(weights=m.state_dict(),optimizer=opt.state_dict(),history=history),temp);temp.replace(ck);save(f'progress-{seed}.json',history)
    torch.save(m.state_dict(),P/f'baseline18-{seed}.pt')
    scores={}
    for label,panel in [('fresh',data.build(3000,388181)),('audit',data.load('audit'))]:
        arrays,scores[label]=predict(m,panel)
        np.savez_compressed(P/f'pred-GQA18-{seed}-{label}.npz',**arrays)
    save(f'eval-GQA18-{seed}.json',scores)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,S))
