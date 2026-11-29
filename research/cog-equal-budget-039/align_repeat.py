from align import *
from scope035 import measure,third
def repeat(job):
    seed,weight=job;torch.set_num_threads(1);m=build(seed,35,8)
    m.parent.m.parent.core.blocks[0].readaddr.load_state_dict(torch.load(DEST/f'align-{seed}-{weight}.pt',weights_only=True))
    result={'repeat':evaluate(m,read(OLD/'last-panel.json'))}
    ds=third();result['Fresh C']=measure(m,jobs(ds,'Log','FreshC'),len(ds))
    (DEST/f'align-repeat-{seed}-{weight}.json').write_text(json.dumps(result))
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:list(ex.map(repeat,[(s,w) for w in (0.,.1,1.) for s in SEEDS]))
