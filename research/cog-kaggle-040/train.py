from architecture import *
import time,hashlib,argparse
@torch.inference_mode()
def evaluate(m,panel,output=None):
    m.eval();x,y,q=panel;device=next(m.parameters()).device;arr=[]
    for X,Y in ((x,y),data.swap(x,y,q)):
        preds=[]
        for j in range(0,len(X),32):
            xx=torch.from_numpy(X[j:j+32]).to(device);yy=torch.from_numpy(Y[j:j+32]).to(device)
            h,_=m.features(xx);z=F.linear(h[yy!=-100],m.parent.core.emb.weight)
            preds.append(z.argmax(-1).reshape(-1,4).cpu().numpy())
        arr.extend([np.concatenate(preds),Y[Y!=-100].reshape(-1,4)])
    p,t,p2,t2=arr;aff=t!=t2
    if output:np.savez_compressed(output,p=p,t=t,p2=p2,t2=t2)
    return dict(n=len(x),paired=int(((~aff)|((p==t)&(p2==t2))).all(1).sum()),strict=int(((p==t)&(p2==t2)).all(1).sum()),errors=int((p!=t).sum()),absent=int((~(p[:,:,None]==t[:,None,:]).any(-1)).sum()))
def run(arm,seed,device):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    root=Path(os.environ['COG_INPUT']);out=Path(os.environ.get('COG_OUTPUT','/kaggle/working/results'));out.mkdir(parents=True,exist_ok=True)
    folder=root/'checkpoints'/f'{arm}-{seed}';r=json.loads((folder/'result.json').read_text())
    assert hashlib.sha256((folder/'checkpoint.pt').read_bytes()).hexdigest()==r['checkpoint_sha256']
    m,opt=build_large(arm,seed);m.eval()
    x,y,q=data.load('audit');sample=tuple(v[:32] for v in (x,y,q))
    cpu=evaluate(m,sample)
    m.to(device)
    for st in opt.state.values():
        for key in ('exp_avg','exp_avg_sq'):st[key]=st[key].to(device)
    with torch.no_grad():
        xx=torch.from_numpy(x[:2]);cpu_model,_=build_large(arm,seed);cpu_model.eval()
        ref=cpu_model(xx);gpu=m(xx.to(device)).cpu()
        error=(gpu-ref).abs().max().item()
        assert error<.002,error
        del cpu_model
    gpu=evaluate(m,sample)
    assert gpu==cpu,(gpu,cpu)
    checkpoint=out/f'{arm}-{seed}.pt';history={}
    if checkpoint.exists():
        saved=torch.load(checkpoint,weights_only=True,map_location=device)
        m.load_state_dict(saved['weights']);opt.load_state_dict(saved['optimizer']);history=saved['history']
    X,Y,_=data.load('train');X=torch.from_numpy(X).to(device);Y=torch.from_numpy(Y).to(device)
    dev=data.build(512,388140)
    for ep in range(10+len(history),19):
        start=time.monotonic();perm=np.random.default_rng(seed+77191+ep-1).permutation(len(X))
        losses=0.;clipped=0
        for j in range(0,len(X),128):
            rows=torch.from_numpy(perm[j:j+128]).to(device)
            m.train();opt.zero_grad(set_to_none=True);loss=m.query_loss(X[rows],Y[rows]);loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.);assert torch.isfinite(norm)
            clipped+=int(norm>1);opt.step();losses+=float(loss.detach())*len(rows)
        history[str(ep)]=dict(epoch=ep,loss=losses/len(X),clipped=clipped,dev=evaluate(m,dev),seconds=time.monotonic()-start)
        temp=checkpoint.with_suffix('.tmp')
        torch.save(dict(weights=m.state_dict(),optimizer=opt.state_dict(),history=history),temp);temp.replace(checkpoint)
        (out/f'progress-{arm}-{seed}.json').write_text(json.dumps(history))
        print(arm,seed,history[str(ep)],flush=True)
    results={name:evaluate(m,panel,out/f'pred-{arm}-{seed}-{name}.npz') for name,panel in [('fresh',data.build(3000,388181)),('audit',data.load('audit'))]}
    results['preflight_max_error']=error;results['parameters']=sum(p.numel() for p in m.parameters())
    (out/f'final-{arm}-{seed}.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('arm');p.add_argument('seed',type=int);p.add_argument('device');a=p.parse_args();run(a.arm,a.seed,a.device)
