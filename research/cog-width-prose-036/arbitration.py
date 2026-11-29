"""Source-swap controls combining authentic evidence sentences with conflicting, edited copies."""
from countqa import *
from scope035 import np,make_rows,s,read
@torch.inference_mode()
def run(seed):
    torch.set_num_threads(1);rows=[x for x in json.loads((P/'counts.json').read_text()) if x['digit'] in (2,3)]
    ds=read(P.parent/'cog-directive-scope-035'/'last-panel.json');out={}
    for name in ('033','035'):
        m=base(seed) if name=='033' else rebuild(P.parent/'cog-directive-scope-035'/f'COG035-{seed}.pt','selective')
        output=[]
        for i,r in enumerate(rows):
            t=r['context'];start=r['start'];lo=max(t.rfind(ch,0,start) for ch in ('.','?','!'))+1
            ends=[v for ch in ('.','?','!') if (v:=t.find(ch,start+len(r['answer'])))>=0];hi=min(ends)+1 if ends else len(t)
            item=dict(r,context=t[lo:hi],start=start-lo)
            facts=[rendered(item,swap) for swap in (False,True)];sources=ds[i%len(ds)][2];record={}
            for style in ('canonical_rule','prose_rule','masked_rule'):
                res=[]
                for assign in (0,1):
                    for order in (0,1):
                        for trusted in (0,1):
                            rule={'canonical_rule':f'Rule: {sources[trusted]}.','prose_rule':f'When the two accounts disagree, use the account from {sources[trusted]}.','masked_rule':'The two accounts disagree.'}[style]
                            passage=rule+' '+'. '.join(sources[j]+': '+facts[j^assign][0].strip().rstrip('.') for j in (order,1-order))+'.'
                            st=None
                            for ch in ids(passage+'\nQuestion: '+r['question']+'\nAnswer in one digit: ').split(192,1):z,st=m(ch,state=st,carry=True)
                            z=z[0,-1];res.append([facts[trusted^assign][1],int(z.argmax()),int(z[48:52].argmax())])
                record[style]=res
            output.append(record)
        out[name]=output
    (P/f'arbitration-{seed}.json').write_text(json.dumps(out))
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,SEEDS))
