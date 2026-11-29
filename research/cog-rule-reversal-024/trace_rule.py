"""Decode rule, record source and their equality from frozen state at the revised digit."""
from study import *

def probe(train,test,labels,testlabels):
    # Equal regularization per feature set, no tuning or test normalization.
    mean=train.mean(0)
    scale=train.std(0).clamp_min(1e-4)
    a=(train-mean)/scale
    b=(test-mean)/scale
    eye=torch.eye(a.size(1),dtype=a.dtype)
    coef=torch.linalg.solve(a.T@a+1.*eye,a.T@(labels*2-1))
    return ((b@coef>0)==testlabels.bool()).reshape(-1,4,3).int().tolist()

@torch.inference_mode()
def collect(m,records,pos):
    feats={}
    labels=[]
    for i in range(0,len(records),12):
        texts=[]
        for w,ns in records[i:i+12]:
            for src in range(2):
                rows=make_rows(w,ns,PAIRS[0],src,'match',pos)
                for action,q in ((1,0),(0,4)):
                    texts.append(rows[q][0])
                    labels.append([src if action else 1-src,src,action])
        # Revision is the sole source word with a colon (rule word ends in a period).
        t=texts[0]; at=max(t.find(v+':') for v in PAIRS[0])
        digit=t.index(':',at+5)+1
        assert t[digit].isdigit()
        x=s.old.ids(texts)
        _,st=m(x[:,:digit+1],carry=True)
        layers=st[0]
        for idx,(r,bank) in enumerate(layers):
            for typ,val in [('recurrent',r),('bank',bank.flatten(1))]:
                feats.setdefault(f'L{idx}_{typ}',[]).append(val.double())
    return {k:torch.cat(v) for k,v in feats.items()},torch.tensor(labels).double()

def run(job):
    seed,pos,lex=job
    tag=f'{seed}-match-{pos}-{lex}'
    m=restore(seed,'owner','ctx-{}-owner-2')
    m.load_state_dict(torch.load(ROOT/(tag+'.pt'),weights_only=True));m.eval()
    test=seal_panel()
    testkeys={key(w) for w,_ in test}
    train=[x for x in panel(140,24812) if key(x[0]) not in testkeys][:96]
    tr,y=collect(m,train,pos);te,labels=collect(m,test,pos)
    out={k:probe(tr[k],te[k],y,labels) for k in tr}
    (ROOT/('trace-'+tag+'.json')).write_text(json.dumps(out,separators=(',',':')))

if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(4) as ex:
        list(ex.map(run,itertools.product(SEEDS,('far','near'),('single','multi'))))
