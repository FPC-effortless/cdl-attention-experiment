from large import *
import hashlib
from concurrent.futures import ProcessPoolExecutor
def preflight(job):
    arm,seed=job;torch.set_num_threads(1);folder=Path('/tmp/cog039')/f'{arm}-{seed}'
    result=json.loads((folder/'result.json').read_text())
    assert hashlib.sha256((folder/'checkpoint.pt').read_bytes()).hexdigest()==result['checkpoint_sha256']
    native,_=old.build(448,arm,seed);native.load_state_dict(torch.load(folder/'checkpoint.pt',weights_only=True)['weights']);native.eval()
    x,y,q=data.load('audit');panel=tuple(v[:32] for v in (x,y,q))
    arrays,scores=predict(native,panel);ref=np.load(old.root/'audit'/f'448-{arm}-{seed}.npz')
    assert np.array_equal(arrays['p'],ref['before'][:32]) and np.array_equal(arrays['p2'],ref['after'][:32])
    m,opt=build_large(arm,seed);m.eval();xx=torch.from_numpy(x[:2])
    with torch.no_grad():
        full=m(xx);parent=native(xx);error=(full-parent).abs().max().item()
        a,state=m(xx[:,:29],carry=True);b=m(xx[:,29:],state)
        stream=(torch.cat((a,b),1)-full).abs().max().item()
    assert error<.001 and stream<.001
    save(f'preflight-{arm}-{seed}.json',dict(checkpoint_sha256=result['checkpoint_sha256'],audit_predictions_exact=True,initial_error=error,streaming_error=stream,parameters=sum(v.numel() for v in m.parameters())))
if __name__=='__main__':
    with ProcessPoolExecutor(2) as ex:list(ex.map(preflight,[(a,s) for a in ('HH','GQA') for s in S]))
