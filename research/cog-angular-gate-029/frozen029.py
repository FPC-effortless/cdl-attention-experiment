from run029 import *
from altlayer import AlternativeLayer
ARMS={'original':(None,None,1.,False),'temp15':(15,None,1.,False),'temp30':(30,None,1.,False),'center':(None,.95,1.,False),'sharp':(30,.95,1.,False),'prefix':(None,None,2.,False),'both':(30,.95,2.,False),'adaptive':(30,.95,1.,True)}
def prepare(seed,tag):
    m=setup(seed,0);l=m.parent.core.blocks[0];l.__class__=AlternativeLayer
    temp,mu,l.prefix_weight,l.adaptive=ARMS[tag]
    with torch.no_grad():
        if temp:l.conf_scale.fill_(math.log(temp))
        if mu:l.conf_threshold.fill_(math.atanh(mu))
    return m.eval()
def run(job):
    seed,tag=job;m=prepare(seed,tag);ws=cases()[0]
    data=score(m,ws[:12],29311,[(7,'first'),(7,'middle'),(7,'last'),(4,'wide')])
    (ROOT/f'frozen-{seed}-{tag}.json').write_text(json.dumps(data,separators=(',',':')))
def confirm(job):
    seed,tag=job;m=prepare(seed,tag)
    data=score(m,cases()[0][12:],29417,list(itertools.product((4,7),('wide','first','middle','last'))))
    (ROOT/f'cal-{seed}-{tag}.json').write_text(json.dumps(data,separators=(',',':')))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as ex:
        list(ex.map(run,itertools.product(SEEDS,ARMS)))
        def rank(tag):
            a=[np.array(json.loads((ROOT/f'frozen-{seed}-{tag}.json').read_text())[k]) for seed in SEEDS for k in ('7-first','7-middle','7-last')]
            return [int(sum(x.all((1,2,3)).sum() for x in a)),int(sum(x[:,:,:,0].all(2).sum() for x in a))]
        scores={t:rank(t) for t in ARMS};win=max(scores,key=scores.get)
        (ROOT/'frozen-choice.json').write_text(json.dumps(dict(best=win,scores=scores)))
        list(ex.map(confirm,itertools.product(SEEDS,sorted(set(['sharp','prefix','adaptive',win])))))
