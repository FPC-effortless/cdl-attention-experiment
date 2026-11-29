"""Offline comparison of separate identity decoding and direct equality decoding."""
from trace_rule import *
def check(job):
    seed,pos=job
    tag=f'{seed}-match-{pos}-single'
    m=restore(seed,'owner','ctx-{}-owner-2')
    m.load_state_dict(torch.load(ROOT/(tag+'.pt'),weights_only=True));m.eval()
    test=seal_panel()
    keys={key(w) for w,_ in test}
    train=[v for v in panel(140,24812) if key(v[0]) not in keys][:96]
    tr,y=collect(m,train,pos);te,t=collect(m,test,pos)
    a=torch.cat(list(tr.values()),1);b=torch.cat(list(te.values()),1)
    mu=a.mean(0);sd=a.std(0).clamp_min(1e-4);a=(a-mu)/sd;b=(b-mu)/sd
    # Dual ridge regression avoids a large feature-space inverse.
    gram=a@a.T
    weights=torch.linalg.solve(gram+torch.eye(len(a),dtype=a.dtype),2*y-1)
    pred=(b@a.T@weights)>0
    labels=t.bool()
    via=pred[:,0]==pred[:,1]
    out=torch.cat((pred==labels,(via==labels[:,2])[:,None]),1).reshape(-1,4,4)
    (ROOT/('decode-'+tag+'.json')).write_text(json.dumps(out.int().tolist(),separators=(',',':')))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as ex:list(ex.map(check,itertools.product(SEEDS,('far','near'))))
