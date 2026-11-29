"""One full additional pass on the original, digest-verified 100,000 training sequences."""
from scale037 import *
def epoch(arm):
    torch.set_num_threads(1);seed=9517;k,p,rate=arm
    m,opt=model(seed,k,p);X=np.load(root/'trainx.npy',mmap_mode='r');Y=np.load(root/'trainy.npy',mmap_mode='r')
    test=data.build(1536,379109);out={'arm':arm,'pre':eval_model(m,test)}
    perm=np.random.default_rng(seed+77191+9).permutation(len(X));norms=[]
    for g in opt.param_groups:g['lr']=rate
    for i,j in enumerate(range(0,len(X),128),1):
        ix=perm[j:j+128];m.train();opt.zero_grad(set_to_none=True);l=m.query_loss(torch.from_numpy(X[ix]),torch.from_numpy(Y[ix]));l.backward();norms.append(float(nn.utils.clip_grad_norm_(m.parameters(),1.)));opt.step()
        if i in (196,391,782):
            out[str(i)]=eval_model(m,test);out['clipped']=sum(x>1 for x in norms);write(f'epoch-{k}-{p}-{rate}.json',out)
    torch.save(m.state_dict(),P/f'epoch-{k}-{p}-{rate}.pt')
if __name__=='__main__':
    x,y,_=data.load('train');np.save(root/'trainx.npy',x);np.save(root/'trainy.npy',y)
    with ProcessPoolExecutor(3) as ex:list(ex.map(epoch,[(24,8,.0005),(96,32,.0005),(24,8,.003)]))
