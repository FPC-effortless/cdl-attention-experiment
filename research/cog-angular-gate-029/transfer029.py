from confirm029 import *
import variants029 as variants
def allchoice():
    tags=['000','010','110','111','prefix','adaptive','combined']
    values={}
    for tag in tags:
        paths=[(ROOT/tag/f'{s}-111-256.json' if tag.isalpha() else ROOT/f'{s}-{tag}-256.json') for s in SEEDS]
        if not all(p.exists() for p in paths):return None
        a=[np.array(json.loads(p.read_text())[k]) for p in paths for k in ('7-first','7-middle')]
        values[tag]=[int(sum(v.all((1,2,3)).sum() for v in a)),int(sum(v[:,:,:,0].all(2).sum() for v in a))]
    best=max(tags,key=values.get);(ROOT/'all-choice.json').write_text(json.dumps(dict(best=best,scores=values)))
    return best
def winner_model(seed,tag):
    if tag=='parent':return setup(seed,0)
    m=variants.advanced(seed,tag) if tag.isalpha() else setup(seed,int(tag[0]))
    p=ROOT/tag/f'{seed}-111-256.pt' if tag.isalpha() else ROOT/f'{seed}-{tag}-256.pt'
    m.load_state_dict(torch.load(p,weights_only=True));return m.eval()
def check(job):
    seed,tag=job;records,families=sealed()
    out={}
    for weights,cal in [('parent','parent'),('parent',tag),(tag,'parent'),(tag,tag)]:
        m=winner_model(seed,weights);l=m.parent.core.blocks[0]
        other=winner_model(seed,cal).parent.core.blocks[0]
        with torch.no_grad():l.conf_scale.copy_(other.conf_scale);l.conf_threshold.copy_(other.conf_threshold)
        for k in ('4-wide','7-first','7-middle','7-last','9-first'):
            ps=families[k]
            for pos in (('near','far') if k=='7-first' else ('far',)):
                flags=[]
                for j in range(0,len(records),4):flags.extend(evaluate(m,'match',pos,records[j:j+4],ps[j:j+4],True))
                out[f'{weights}-{cal}-{k}-{pos}']=flags
    (ROOT/f'transfer-{seed}.json').write_text(json.dumps(out,separators=(',',':')))
if __name__=='__main__':
    torch.set_num_threads(1)
    best=allchoice()
    while not best:time.sleep(3);best=allchoice()
    with ProcessPoolExecutor(3) as ex:list(ex.map(check,[(s,best) for s in SEEDS]))
