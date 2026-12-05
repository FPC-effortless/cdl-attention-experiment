"""Frozen reading control: one fixed chronological article, same source-token budget."""
import argparse,collections as C,hashlib,json,math,random,statistics,time
from pathlib import Path
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForQuestionAnswering,AutoTokenizer
from run import digest,metrics,norm,tokens,sha,N
from corpus import clark
STOP={'the','a','an','what','is','of','in','does','which','who','did','for','to','was','at','and','has','do','be'}
SEP=' … '
def selector(mode):
    def pick(tk,q,s,df,n):
        qids=tk.encode(q,add_special_tokens=False).ids[:52]; budget=N-1-len(qids)
        t=tk.encode(s,add_special_tokens=False); off=t.offsets
        if not off:return ''
        def snippet(i,j):return s[off[i][0]:off[j-1][1]]
        if len(off)<=budget:return snippet(0,len(off))
        qt=set(tokens(q))-STOP
        # IDF derives only from already eligible articles at the question's date.
        ww={w:1+math.log((n+1)/(df[w]+1)) for w in qt}
        frag_limit=budget if mode=='idf' else (budget-8)//2
        def candidates(w):
            last=max(0,len(off)-w)
            starts=sorted(set(range(0,last+1,max(1,w//4)))|{last})
            out=[]
            for i in starts:
                j=min(i+w,len(off))
                c=C.Counter(tokens(snippet(i,j)))
                score=sum(ww[x]*(1+0.08*min(c[x],5)) for x in qt if c[x])
                # A sentence containing multiple query terms is stronger evidence than
                # unrelated mentions spread across an article. No semantic or answer labels.
                import re
                density=max((sum(ww[k] for k in qt.intersection(tokens(sentence)))
                             for sentence in re.split(r'(?<=[.!?])\s+|\n+',snippet(i,j))),default=0)
                out.append((score+.5*density,-i,i,j))
            return sorted(out,reverse=True)
        win=candidates(frag_limit)
        if mode=='idf':return snippet(win[0][2],win[0][3])
        i,j=win[0][2:]
        choices=[c for c in win[1:] if c[3]<=i or c[2]>=j]
        if not choices:return snippet(win[0][2],win[0][3])
        u,v=choices[0][2:]
        parts=[snippet(a,b) for a,b in sorted(((i,j),(u,v)))]
        stitched=SEP.join(parts)
        # Retokenization at a new start can change the count; never exceed budget.
        if len(tk.encode(stitched,add_special_tokens=False).ids)>budget:return parts[0]
        return stitched
    return pick
def paired(rows,ans,ref):
    out={}
    for slice in ('changed','stable'):
        js=[i for i,r in enumerate(rows) if r['kind']==slice and (slice=='stable' or r['before'] is not None)]
        h=C.defaultdict(list);g=l=0
        for i in js:
            r=rows[i]; j=r['before']
            av=ans[i]==r['answer'];bv=ref[i]==r['answer']
            if slice=='changed':
                av=av and ans[j]==rows[j]['answer'];bv=bv and ref[j]==rows[j]['answer']
            g+=bool(av and not bv);l+=bool(bv and not av); h[r['q']].append(int(av)-int(bv))
        v=[(sum(x),len(x)) for x in h.values()];rng=random.Random(562);vv=[]
        for _ in range(3000):
            b=rng.choices(v,k=len(v));vv.append(sum(a for a,_ in b)/sum(n for _,n in b))
        vv.sort();out[slice]={'gain':g,'loss':l,'n':len(js),'clusters':len(v),'ci95':[vv[75],vv[2924]]}
    return out
def read(model,tok,entries):
    pred={}; stats={}
    for j in range(0,len(entries),24):
        rr=entries[j:j+24]
        t=tok([q for q,s in rr],[s for q,s in rr],padding=True,max_length=384,truncation='only_second',return_tensors='pt',return_offsets_mapping=True)
        off=t.pop('offset_mapping'); lengths=t.attention_mask.sum(1).tolist()
        # Segment labels exclude the synthetic gap and prevent answers spanning two excerpts.
        seg=[]; trunc=[]
        for i,(_,s) in enumerate(rr):
            split=s.find(SEP); v=[]
            for k,(a,b) in enumerate(off[i].tolist()):
                if t.sequence_ids(i)[k]!=1:v.append(0)
                elif split<0 or b<=split:v.append(1)
                elif a>=split+len(SEP):v.append(2)
                else:v.append(0)
            seg.append(v); trunc.append(max(x[1] for k,x in enumerate(off[i].tolist()) if t.sequence_ids(i)[k]==1)<len(s.rstrip()))
        with torch.inference_mode():
            z=model(**t); n=z.start_logits.shape[1]; ii=torch.arange(n);dist=ii[None,:]-ii[:,None]
            sg=torch.tensor(seg); m=(dist>=0)&(dist<20)&(sg[:,:,None]>0)&(sg[:,:,None]==sg[:,None,:])
            comb=z.start_logits[:,:,None]+z.end_logits[:,None,:]
            val,idx=comb.masked_fill(~m,-1e5).flatten(1).max(-1)
        for i,k in enumerate(idx.tolist()):
            a,b=divmod(k,n); q,s=rr[i]
            pred[q,s]=norm(s[int(off[i,a,0]):int(off[i,b,1])]) if val[i]>-1e4 else ''
            stats[q,s]=(lengths[i],trunc[i])
        if j%240==0:print('read',j,len(entries),flush=True)
    return pred,stats
def main():
    ap=argparse.ArgumentParser();ap.add_argument('tokenizer',type=Path);ap.add_argument('data',type=Path);ap.add_argument('reference',type=Path);ap.add_argument('--out',type=Path,default=Path('.'));a=ap.parse_args()
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);a.out.mkdir(exist_ok=True,parents=True)
    tk=Tokenizer.from_file(str(a.tokenizer)); panes={}; case=None
    for mode in ('overlap','idf','two_excerpts'):
        rows,r=clark(tk,a.data,None if mode=='overlap' else selector(mode))
        assert len(r)==1518
        if case is not None:
            assert [(v['q'],v['cut'],v['kind'],v['before'],v['article'],v['answer']) for v in r]==[(v['q'],v['cut'],v['kind'],v['before'],v['article'],v['answer']) for v in case]
        case=r
        selected=[rows[z['indices'][0]][:2] if z['indices'][0] is not None else ('','') for z in r]
        assert all(not p[1] or len(tk.encode(p[0],add_special_tokens=False).ids[:52])+1+len(tk.encode(p[1],add_special_tokens=False).ids)<=196 for p in selected)
        panes[mode]=(selected,r);print('prepared',mode,len(r),len(set(selected)),flush=True)
    pool=sorted({p for selected,r in panes.values() for p in selected if p[1]})
    model=AutoModelForQuestionAnswering.from_pretrained(str(a.reference),local_files_only=True,use_safetensors=True).eval()
    tok=AutoTokenizer.from_pretrained(str(a.reference),local_files_only=True,use_fast=True)
    pred,stats=read(model,tok,pool)
    out={};ans_base=[pred.get(p,'') for p in panes['overlap'][0]]
    for mode,(selected,r) in panes.items():
        ans=[pred.get(p,'') for p in selected]; j=[i for i,v in enumerate(r) if v['kind']=='changed' and v['before'] is not None]
        out[mode]=dict(metrics=metrics(r,ans),both_annotated=sum(r[i]['rank1'] and r[r[i]['before']]['rank1'] for i in j),
          pair_literal=sum(r[i]['literal'] and r[r[i]['before']]['literal'] for i in j),changed_passages_vs_overlap=sum(a!=b for a,b in zip(selected,panes['overlap'][0])),
          avg_reader_tokens=statistics.mean(stats[x][0] for x in selected if x in stats),maybe_reader_truncated=sum(stats[x][1] for x in selected if x in stats),paired_vs_overlap=paired(r,ans,ans_base))
        with (a.out/f'rows-{mode}.jsonl').open('w') as f:
            for v,p,y in zip(r,selected,ans):
                f.write(json.dumps(dict(q=v['q'],cut=v['cut'],kind=v['kind'],before=v['before'],article=v['article'],passage_sha256=digest(p[1]),prediction_sha256=digest(y),literal=v['literal'],exact=v['answer']==y,stale=(y==r[v['before']]['answer'] if v['kind']=='changed' and v['before'] is not None else False)))+'\n')
    result=dict(method='one fixed causal BM25+freshness top article; original contiguous lexical overlap vs IDF contiguous vs two IDF excerpts; one fixed MiniLM read per snapshot',frozen_reader=(a.reference/'REVISION').read_text().strip(),reader_sha256=sha(a.reference/'model.safetensors'),tokenizer_sha256=sha(a.tokenizer),unique_passages_scored=len(pool),clark_hashes={n:sha(a.data/n) for n in ('questions.csv','timestamp_to_questions.json','external_sources.json','property_to_results.csv')},results=out)
    (a.out/'RESULTS.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
