"""Paired readouts and surgical interventions on unchanged COG-029 weights."""
from pathlib import Path
import sys, json, re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'cog-angular-gate-029'))
from transfer029 import winner_model, sealed, SEEDS, make_rows, torch, s, np
import altlayer

def probes(text, pair, src):
    start=text.index(pair[src]+':')
    logs=list(re.finditer(r'Log: +([A-Za-z]+):([0-3])\. ',text))
    assert len(logs)==4
    end=logs[2].start();query=text.index('What code for ')
    suffix=text[query:];owner=suffix.split()[-1][:-1]
    index=next(i for i,e in enumerate(logs) if e[1]==owner)
    digit=text.index('.',start)-1
    rule=text.index('.') 
    sample=start+len(pair[src])
    phases={'pre':text[:start]+suffix,'post':text[:end]+suffix,'final':text,
            'own':text[:logs[index].end()]+suffix,'after_third':text[:logs[2].end()]+suffix}
    jobs=[(name,t,(),()) for name,t in phases.items()]
    for phase in ('post','final'):
        for mask,spans in [('digit',[(digit,digit+1)]),('clause',[(start,end)])]:
            jobs.append((phase+'_'+mask,phases[phase],spans,()))
        jobs.append((phase+'_omit',phases[phase][:start]+phases[phase][end:],(),()))
    for idx in (2,3):
        jobs.append(('final_block_log'+str(idx+1),text,[(logs[idx].start(),logs[idx].end())],()))
    for mask,spans in [('later',[(end,query)]),('other_later',[(e.start(),e.end()) for e in logs[2:] if e[1]!=owner]),('all_after_own',[(logs[index].end(),query)])]:
        jobs.append(('final_block_'+mask,text,spans,()))
    for phase in ('pre','post','final'):
        for k in ('load','sample','both'):
            hooks=tuple((n,p) for n,p in [('load',rule),('sample',sample)] if k=='both' or k==n)
            # For a prefix that ends before the sample, force no sample anywhere.
            if phase=='pre':hooks=tuple((n,p if n=='load' else -1) for n,p in hooks)
            jobs.append((phase+'_oracle_'+k,phases[phase],(),hooks))
    return jobs,index

@torch.inference_mode()
def replay(seed):
    torch.set_num_threads(1)
    m=winner_model(seed,'prefix');layer=m.parent.core.blocks[0]
    ws,pairs=sealed();saved=json.loads((ROOT.parent/'cog-angular-gate-029'/f'confirm-{seed}-prefix.json').read_text())
    parent_flags=np.array(saved['flags']['7-first']['normal'])
    output=defaultdict(lambda:np.zeros((48,2,2,4),dtype=np.int16))
    indices=np.zeros((48,4),int);labels=np.zeros((48,2,2,4),int)
    batches=defaultdict(list)
    for wi,record in enumerate(ws):
        for src in (0,1):
            pair=pairs['7-first'][wi]
            for j,(text,label) in enumerate(make_rows(*record,pair,src,'match','far')):
                jobs,index=probes(text,pair,src)
                loc=(wi,src,j//4,j%4);indices[wi,j%4]=index;labels[loc]=label
                for name,t,spans,hooks in jobs:batches[name,len(t)].append((loc,t,spans,hooks))
    native=altlayer.delta
    for (name,length),rows in batches.items():
        for i in range(0,len(rows),64):
            chunk=rows[i:i+64];x=s.old.ids([v[1] for v in chunk])
            allowed=torch.ones_like(x,dtype=torch.bool)
            for r,(_,_,spans,_) in enumerate(chunk):
                for lo,hi in spans:allowed[r,lo:hi]=False
            def masked(k,v,q,g,state):return native(k,v,q,g*allowed,state)
            handles=[]
            try:
                if not allowed.all():altlayer.delta=masked
                for h,mod in [('load',layer.load_key),('sample',layer.sample_match)]:
                    if h not in dict(chunk[0][3]):continue
                    pos=[dict(row[3])[h] for row in chunk]
                    def override(mod,args,z,pos=pos):
                        out=torch.full_like(z,-24)
                        for r,p in enumerate(pos):
                            if p>=0:out[r,p]=24
                        return out
                    handles.append(mod.register_forward_hook(override))
                pred=m(x)[:,-1].argmax(-1).tolist()
            finally:
                altlayer.delta=native
                for h in handles:h.remove()
            for row,p in zip(chunk,pred):output[name][row[0]]=p
    assert np.array_equal(parent_flags,output['final']==labels)
    assert np.array_equal(np.array(saved['flags']['7-first']['timing']),output['final_oracle_both']==labels)
    result={'predictions':{k:v.tolist() for k,v in output.items()},'labels':labels.tolist(),'log_index':indices.tolist()}
    (ROOT/f'replay-{seed}.json').write_text(json.dumps(result,separators=(',',':')))
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:list(ex.map(replay,SEEDS))
