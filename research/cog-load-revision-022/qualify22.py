from contextual import *
import transfer,time
from owners import test as owner_test
def file_for(seed,tag):
    return ROOT/(tag.format(seed)+'.json')
def select():
    choices=[]
    win=json.loads((ROOT/'selection.json').read_text())
    for start in win:
        choices += [(start,'{}-'+start+'-'+arm+'-256') for arm in ('independent',win[start])]
        choices += [(start,'ctx-{}-'+start+'-'+str(a)) for a in (0,.5,2)]
    paths=[file_for(seed,t) for _,t in choices for seed in SEEDS]
    while not all(p.exists() for p in paths):time.sleep(2)
    scores={tag:np.array([json.loads(file_for(seed,tag).read_text())['dev'] for seed in SEEDS]).sum((0,1)).tolist() for _,tag in choices}
    winners={start:max([t for k,t in choices if k==start],key=lambda t:scores[t]) for start in win}
    (ROOT/'confirm-selection.json').write_text(json.dumps(dict(scores=scores,winners=winners)))
    return winners
def restore(seed,start,tag):
    m=model(seed,start)
    if tag!='parent':
        if tag.startswith('ctx'):patch(m,float(tag.rsplit('-',1)[1]))
        m.load_state_dict(torch.load(ROOT/(tag.format(seed)+'.pt'),weights_only=True))
    return m.eval()
@torch.inference_mode()
def run(job):
    seed,start,tag=job;m=restore(seed,start,tag)
    rng=np.random.default_rng(22507);ws=worlds(192,rng);random_rosters=[names(rng) for w in ws]
    data={}
    for condition in ('known','random_names','random_names_sources','long_names'):
        groups=[]
        for w,ns in zip(ws,random_rosters):
            ns=s.NAMES if condition=='known' else ('Milena','Tamino','Rohana','Belira') if condition=='long_names' else ns
            groups.append(sum([[(t.replace('File:','Proof:').replace('Tale:','Fable:') if condition=='random_names_sources' else t,y) for t,y in render(w,ns,'facts',role)] for role in ('File','Tale')],[]))
        flags=[]
        for j in range(0,len(groups),12):
            z,y=s.old.forward(m,sum(groups[j:j+12],[]));flags.extend((z.argmax(1)==y).reshape(-1,8).int().tolist())
        data[condition]=flags
    data['two_person']=owner_test(m,FRESH)
    prefix=f'{seed}-{start}-{tag.format(seed)}'
    (ROOT/f'confirm-{prefix}.json').write_text(json.dumps(data,separators=(',',':')))
    orig=s.setup
    try:
        s.setup=lambda *args:m;transfer.ROOT=ROOT/f'joint-{prefix}';transfer.ROOT.mkdir(exist_ok=True);transfer.run((seed,-1))
    finally:s.setup=orig
if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1:]:jobs=[(seed,start,'parent') for seed in SEEDS for start in ('owner','revision')]
    else:
        winners=select();jobs=[]
        for start,tag in winners.items():
            control='ctx-{}-'+start+'-0' if tag.startswith('ctx') else '{}-'+start+'-independent-256'
            jobs += [(seed,start,t) for t in sorted(set([tag,control])) for seed in SEEDS]
    with ProcessPoolExecutor(4) as ex:list(ex.map(run,jobs))
