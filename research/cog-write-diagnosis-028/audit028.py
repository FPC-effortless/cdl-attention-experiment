from pathlib import Path
import json,sys,itertools
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parent
PREV=ROOT.parent/'cog-circuit-binding-027'
sys.path.insert(0,str(PREV))
from sealed027 import fresh,get_model
from binding027 import make_rows,s,SEEDS,torch,np,F
import circuit

@torch.inference_mode()
def audit(seed):
    m=get_model(seed,'aux00');l=m.parent.core.blocks[0];records,pairs,_=fresh()
    out={};tele=[]
    for j in range(0,len(records),4):
        rows=[];ends=[];loads=[];digit=[];sample=[];qid=[]
        for n,(w,ns) in enumerate(records[j:j+4],j):
            for src in (0,1):
                g=make_rows(w,ns,pairs[n],src,'match','far')
                for t,y in g:
                    start=t.index(pairs[n][src]+':')
                    rows.append((t,y));loads.append(t.index('Rule: ')+9);sample.append(start+3)
                    digit.append(t.index(':',start+5)+1)
        assert len(set(digit))==1
        at=digit[0]
        def force(pos):
            def hook(mod,args,z):
                a=torch.full_like(z,-24);a[torch.arange(len(z)),pos]=24
                return a
            return hook
        hooks=[l.load_key.register_forward_hook(force(loads)),l.sample_match.register_forward_hook(force(sample))]
        original=circuit.delta
        try:
            for mode in ('original','skip','gain','wrong_gain','address','wrong_address','both','wrong_both','accept_only','reject_only','threshold','threshold_skip'):
                def intervention(k,v,q,g,bank):
                    own=q[:,-1].reshape(-1,4,q.size(-1))
                    target=own[:,0].repeat_interleave(4,0);other=own[:,1].repeat_interleave(4,0)
                    allow=(torch.arange(len(k))%8<4).to(g)
                    if mode=='original':
                        _,b=original(k[:,:at],v[:,:at],q[:,:at],g[:,:at],bank)
                        kw=k[:,at];res=v[:,at]-(kw[:,None]@b).squeeze(1)
                        overlap=(kw*target).sum(-1)
                        overlaps=(kw.reshape(-1,4,kw.size(-1))[:,0,None]*own).sum(-1)
                        cc=torch.stack([g[:,at],res.norm(dim=1),overlap,
                           overlaps[:,1:].abs().max(1).values.repeat_interleave(4),
                           (overlap*g[:,at])*res.norm(dim=1)],1)
                        tele.extend(cc[::4].reshape(-1,2,5).tolist())
                    elif mode!='original':
                        g=g.clone();k=k.clone()
                        if mode=='skip':g[:,at]=0
                        if mode in ('gain','both','wrong_both'):g[:,at]=allow
                        if mode=='wrong_gain':g[:,at]=1-allow
                        if mode=='accept_only':g[:,at]=torch.where(allow.bool(),1.,g[:,at])
                        if mode=='reject_only':g[:,at]=g[:,at]*allow
                        if mode in ('threshold','threshold_skip'):
                            # Recompute the timed compare from local keys without using accept labels.
                            x=s.old.ids([t for t,_ in rows])
                            h,_,_=m.parent.local(x,m.parent.core.emb)
                            enc=F.normalize(l.encoder(l.norm(h)),dim=-1)
                            ix=torch.arange(len(rows))
                            cosine=(enc[ix,loads]*enc[ix,sample]).sum(-1)
                            decision=(cosine>.99).to(g)
                            g[:,at]=decision if mode=='threshold' else g[:,at]*decision
                        if mode in ('address','both'):k[:,at]=target
                        if mode in ('wrong_address','wrong_both'):k[:,at]=other
                    return original(k,v,q,g,bank)
                circuit.delta=intervention
                z,y=s.old.forward(m,rows)
                flags=(z.argmax(1)==y).int().reshape(-1,2,4)
                out.setdefault(mode,[]).extend(flags.tolist())
        finally:
            circuit.delta=original
            for h in hooks:h.remove()
    past=json.loads((PREV/'sealed'/f'oracle-{seed}-aux00.json').read_text())['far_both']
    assert np.array_equal(np.array(out['original'])[:,:,0],np.array(past).reshape(-1,2))
    (ROOT/f'audit-{seed}.json').write_text(json.dumps(dict(flags=out,telemetry=tele),separators=(',',':')))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as pool:list(pool.map(audit,SEEDS))
