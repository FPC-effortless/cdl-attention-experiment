"""Compare 8 and 32 payload coordinates after the same complete tenth training pass."""
from baseline import *
from compare import predict

def run_axis(seed):
    torch.set_num_threads(1)
    narrow,opt=model(seed,24,8)
    if seed==9517:
        narrow.load_state_dict(torch.load(old.P/'epoch-24-8-0.0005.pt',weights_only=True))
    else:
        x=np.load(old.root/'trainx.npy',mmap_mode='r');y=np.load(old.root/'trainy.npy',mmap_mode='r')
        perm=np.random.default_rng(seed+77191+9).permutation(len(x))
        for g in opt.param_groups:g['lr']=RATE
        for j in range(0,len(x),128):
            rows=perm[j:j+128];narrow.train();opt.zero_grad(set_to_none=True)
            loss=narrow.query_loss(torch.from_numpy(x[rows]),torch.from_numpy(y[rows]))
            loss.backward();torch.nn.utils.clip_grad_norm_(narrow.parameters(),1.);opt.step()
        torch.save(narrow.state_dict(),P/f'epoch10-narrow-{seed}.pt')
    wide,_=model(seed,24,32)
    wide.load_state_dict(torch.load(P/f'epoch10-wide-{seed}.pt',weights_only=True))
    panel=data.build(3000,388181)
    for size,m in ((8,narrow),(32,wide)):
        arr,summary=predict(m,panel)
        np.savez_compressed(P/f'axis10-{seed}-{size}.npz',**arr)
        save(f'axis10-{seed}-{size}.json',summary)

if __name__=='__main__':
    for seed in S:
        dest=P/f'epoch10-wide-{seed}.pt'
        if not dest.exists():
            ck=torch.load(P/f'epoch-state-{seed}.pt',weights_only=True)
            assert list(ck['history'])==['10']
            torch.save(ck['weights'],dest)
    with ProcessPoolExecutor(3) as ex:list(ex.map(run_axis,S))
