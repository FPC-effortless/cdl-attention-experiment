"""Probe effective gain and address at both subsequently introduced fact digits."""
from replay import *
@torch.inference_mode()
def run(seed):
    torch.set_num_threads(1);m=winner_model(seed,'prefix');ws,p=sealed();native=altlayer.delta
    groups=defaultdict(list)
    for wi,rec in enumerate(ws):
        for src in (0,1):
            for j,(t,y) in enumerate(make_rows(*rec,p['7-first'][wi],src,'match','far')):
                pos=[a.start(1) for a in re.finditer(r'Log: +[A-Za-z]+:([0-3])',t)][2:]
                groups[len(t)].append(((wi,src,j//4,j%4),t,y,pos))
    out={};stats=[]
    for fix_addr in (False,True):
        for value in (None,0.,.25,.5,.75,1.):
            flags=np.zeros((48,2,2,4),int)
            for group in groups.values():
                for i in range(0,len(group),64):
                    rows=group[i:i+64];x=s.old.ids([r[1] for r in rows])
                    def intervention(k,v,q,g,state):
                        ix=torch.arange(len(rows));dest=torch.tensor([r[3] for r in rows])
                        if fix_addr:k=k.clone()
                        if value is not None:g=g.clone()
                        for e in (0,1):
                            at=dest[:,e];owner=q[:,-1].reshape(-1,4,q.size(-1))[:,2+e].repeat_interleave(4,0)
                            if not fix_addr and value is None:
                                stats.extend(torch.stack([g[ix,at],(k[ix,at]*owner).sum(-1)],-1)[::4].tolist())
                            if fix_addr:k[ix,at]=owner
                            if value is not None:g[ix,at]=value
                        return native(k,v,q,g,state)
                    try:
                        altlayer.delta=intervention;pred=m(x)[:,-1].argmax(-1).tolist()
                    finally:altlayer.delta=native
                    for (loc,t,y,_),v in zip(rows,pred):flags[loc]=int(v==y)
            out[f'{fix_addr}-{value}']=flags.tolist()
    reference=json.loads((ROOT.parent/'cog-angular-gate-029'/f'confirm-{seed}-prefix.json').read_text())['flags']['7-first']['normal']
    assert np.array_equal(out['False-None'],reference)
    (ROOT/f'later-{seed}.json').write_text(json.dumps(dict(flags=out,gain_address=stats),separators=(',',':')))
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,SEEDS))
