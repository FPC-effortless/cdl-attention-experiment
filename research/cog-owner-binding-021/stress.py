"""First-letter shortcuts, name length, order of letters and passage formatting."""
from owners import *
PANELS={'initial':('Zab','Zep','Zik','Zon'),'middle':('Aub','Duf','Luz','Muw'),'ending':('Mix','Dox','Vex','Pax'),
        'anagrams':('Aab','Aba','Baa','Bab'),'long':('Milena','Tamino','Rohana','Belira'),'short':('Li','Bo','Su','Ke')}
@torch.inference_mode()
def audit(m):
    m.eval();out={}
    for key,ns in list(PANELS.items())+[('compact',FRESH),('new_labels',FRESH)]:
        groups=[quartet(a,b,x,y) for a,b in itertools.combinations(ns,2) for x,y in itertools.permutations(range(4),2)]
        flags=[]
        for j in range(0,len(groups),8):
            rows=sum(groups[j:j+8],[])
            if key=='compact':rows=[(t.replace('           ',' '),v) for t,v in rows]
            if key=='new_labels':rows=[(t.replace('Log:', 'Note:').replace('What code for','Which value for'),v) for t,v in rows]
            z,y=s.old.forward(m,rows);flags.extend((z.argmax(1)==y).reshape(-1,4).int().tolist())
        out[key]=flags
    return out
def run(job):
    seed,mode=job;m=start(seed)
    if mode!='parent':m.load_state_dict(torch.load(ROOT/(mode+'.pt'),weights_only=True))
    (ROOT/f'stress-{seed}-{mode}.json').write_text(json.dumps(audit(m)))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,[(seed,mode.format(seed=seed)) for mode in sys.argv[1:] for seed in s.SEEDS]))
