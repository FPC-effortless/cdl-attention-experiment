"""Frozen-backbone, open-answer transfer: SQuAD 1.1 -> CLARK-News."""
import argparse, collections as C, csv, datetime as D, hashlib, json, math, random, re, statistics, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from tokenizers import Tokenizer
from model import Model,Config
from intake import tokens,url,sha

def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def norm(s):return ' '.join(w for w in tokens(s) if w not in ('a','an','the'))
N=192
def windows(enc,q,text):
    qi=q.ids[:52]; tn=N-len(qi)-1
    if not enc.ids:return []
    starts=list(range(0,max(1,len(enc.ids)-tn+1),tn//2))
    if starts[-1]!=max(0,len(enc.ids)-tn):starts.append(max(0,len(enc.ids)-tn))
    qt=set(tokens(q._text)) if hasattr(q,'_text') else ()
    return [(i,qi,enc.ids[i:i+tn],enc.offsets[i:i+tn]) for i in starts]
def bestwindows(tk,q,text):
    e=tk.encode(text,add_special_tokens=False);Q=tk.encode(q,add_special_tokens=False)
    qt=set(tokens(q))-{'the','a','an','what','is','of','in','does','which','who','did','for','to','was','at','and','has','do','be'}
    out=[]
    for i,qi,edi,off in windows(e,Q,text):
        lo,hi=off[0][0],off[-1][1]
        words=tokens(text[lo:hi]); ct=C.Counter(words)
        match=sum(1+0.08*min(ct[w],5) for w in qt if ct[w])
        out.append((match,-i,qi,edi,off))
    return sorted(out,key=lambda x:x[:2],reverse=True)
def packet(tk,w,article):
    _,_,qi,di,off=w;k=1+len(qi)
    # EOS acts as a segment separator and null location; pad is always masked.
    sep=tk.token_to_id('<eos>')
    if sep is None:sep=tk.token_to_id('</s>')
    if sep is None:raise ValueError('missing eos')
    return (qi+[sep]+di+[sep]*(N-k-len(di)),k,off,article)
def matchspan(off,lo,hi):
    hits=[i for i,(a,b) in enumerate(off) if a<hi and b>lo]
    if hits and off[hits[0]][0]<=lo and off[hits[-1]][1]>=hi and hits[-1]-hits[0]<20:
        return hits[0],hits[-1]
def sq(tk,p):
    allq=[(a['title'],v['context'],q) for a in json.loads(p.read_text())['data'] for v in a['paragraphs'] for q in v['qas']]
    random.Random(205).shuffle(allq)
    tr=[]; dv=[]
    for title,doc,q in allq:
        dst=dv if int(digest(title)[:8],16)%10==0 else tr
        lim=384 if dst is dv else 3072
        if len(dst)>=lim:continue
        wins=bestwindows(tk,q['question'],doc)
        if not wins:continue
        a=q['answers'][0]; lo=a['answer_start'];hi=lo+len(a['text'])
        pos=next(((w,m) for w in wins if (m:=matchspan(w[-1],lo,hi)) is not None),None)
        if pos is None:continue
        w,m=pos;x=packet(tk,w,doc)
        dst.append((x,(x[1]+m[0],x[1]+m[1])))
        if len(dst)%3==1 and len(dst)<lim and wins[0]!=w:
            dst.append((packet(tk,wins[0],doc),(0,0)))
        if len(tr)>=3072 and len(dv)>=384:break
    return tr,dv
def clark(tk,p):
    hist=C.defaultdict(list)
    for r in csv.DictReader((p/'questions.csv').open()):hist[r['Question']].append(r)
    by=C.defaultdict(list)
    for r in csv.DictReader((p/'property_to_results.csv').open()):
        if r['selected_link'] and r['subjectLabel'] and r['objectLabel']:by[r['propertyLabel'],r['objectLabel'].strip().casefold()].append(r)
    docs=[]; seen=set()
    raw=json.loads((p/'external_sources.json').read_text())
    for t,l,r in sorted((t,l,r) for l,rr in raw.items() for t,r in rr.items()):
        ar=r['archive_url']; s=r['source_text']
        if not ar or ar in seen or not s.strip() or (r['source_timestamp'] and r['source_timestamp'][:10]>t[:10]):continue
        seen.add(ar); c=C.Counter(tokens(s));docs.append((t,l,c,sum(c.values()),s))
    instances=[]; previous={}; windows_by={}; ps=[]
    for t,qs in sorted(json.loads((p/'timestamp_to_questions.json').read_text()).items()):
        elig=[i for i,d in enumerate(docs) if d[0]<=t];df=C.Counter(); urls=C.defaultdict(list)
        for i in elig:df.update(docs[i][2].keys());urls[url(docs[i][1])].append(i)
        avg=statistics.mean(docs[i][3] for i in elig)
        today=D.date.fromisoformat(t[:10])
        fresh={i:2**(-(today-D.date.fromisoformat(docs[i][0][:10])).days/365.25) for i in elig}
        for q in sorted(set(qs)):
            valid=[r for r in hist[q] if (not r['Known start timestamp'] or r['Known start timestamp']<=t) and (not r['Known end timestamp'] or t<r['Known end timestamp']) and r['Answer'].strip()]
            aset={r['Answer'].strip().casefold() for r in valid}
            if len(aset)!=1 or next(iter(aset)) in ('yes','no','none'):continue
            a=next(iter(aset)); prev=previous.get(q)
            previous[q]=(a,None)
            qt=set(tokens(q))
            def score(i):
                c=docs[i][2];dv=.25+.75*docs[i][3]/avg
                return sum(math.log1p((len(elig)-df[w]+.5)/(df[w]+.5))*2.2*c[w]/(c[w]+1.2*dv) for w in qt if c[w])+2*fresh[i]
            order=sorted(elig,key=lambda i:(score(i),docs[i][0],-i),reverse=True)[:5]
            # Candidate windows are fixed before consulting gold URLs/answers.
            ix=[]
            for i in order:
                key=(q,i)
                if key not in windows_by:
                    w=bestwindows(tk,q,docs[i][4]); windows_by[key]=(len(ps) if w else None)
                    if w:ps.append(packet(tk,w[0],docs[i][4]))
                ix.append(windows_by[key])
            label_links={url(r['selected_link']) for v in valid for r in by[v['Question type'],a] if ' '+' '.join(tokens(r['subjectLabel']))+' ' in ' '+' '.join(tokens(q))+' ' and (not r['startDate'] or r['startDate']==v['Start timestamp'])}
            gold={i for l in label_links for i in urls[l]}
            if not gold:continue
            mode='first' if prev is None else ('stable' if prev[0]==a else 'changed')
            previous[q]=(a,len(instances))
            instances.append(dict(q=digest(q),cut=t,answer=norm(a),before=prev[1] if prev else None,kind=mode,indices=ix,rank1=order[0] in gold,rank5=any(i in gold for i in order),literal=any(' '+norm(a)+' ' in ' '+norm(ps[j][3][ps[j][2][0][0]:ps[j][2][-1][1]])+' ' for j in ix if j is not None)))
    return ps,instances
class Head(nn.Module):
    def __init__(self):
        super().__init__();self.proj=nn.Sequential(nn.LayerNorm(192),nn.Linear(192,96),nn.GELU(),nn.Linear(96,2))
    def forward(self,x,m,n=0):
        return self.proj(x.to(torch.float32)).masked_fill(~m[...,None],-1e4)
@torch.inference_mode()
def representations(model,rows):
    for k in range(0,len(rows),32):
        rs=rows[k:k+32]; ids=torch.tensor([a[0] for a in rs])
        x=model.emb(ids)
        for layer in model.layers:x,_=layer(x)
        x=model.norm(x)
        Q=torch.stack([x[i,r[1]-1] for i,r in enumerate(rs)])
        m=torch.zeros(len(rs),N,dtype=torch.bool)
        for i,r in enumerate(rs):m[i,0]=True;m[i,r[1]:r[1]+len(r[2])]=True
        yield torch.cat((x,Q[:,None,:].expand_as(x)),-1).to(torch.float16),m
def fit(model,tr,dv,seed):
    xr=[];ms=[]
    for x,m in representations(model,[p for p,_ in tr+dv]):xr.append(x);ms.append(m)
    x=torch.cat(xr); m=torch.cat(ms); y=torch.tensor([v for _,v in tr+dv])
    torch.manual_seed(seed); h=Head();opt=torch.optim.AdamW(h.parameters(),lr=.002)
    def loss(ids):
        z=h(x[ids],m[ids])
        return sum(F.cross_entropy(z[...,k],y[ids,k]) for k in (0,1))/2
    best=None; progression=[]
    for epoch in range(8):
        h.train()
        for batch in torch.randperm(len(tr)).split(64):
            opt.zero_grad();l=loss(batch);l.backward();opt.step()
        h.eval()
        with torch.no_grad():vl=sum(float(loss(batch))*len(batch) for batch in torch.arange(len(tr),len(x)).split(64))/len(dv)
        progression.append(vl)
        if best is None or vl<best[0]:best=(vl,{k:v.clone() for k,v in h.state_dict().items()},epoch)
    h.load_state_dict(best[1]);return h,progression,best[2]
@torch.no_grad()
def read(model,h,rows):
    answers=[]
    ds=torch.arange(N); allowed=((ds[None,:]-ds[:,None])>=0)&((ds[None,:]-ds[:,None])<20)&(ds[:,None]>0)
    for x,m in representations(model,rows):
        z=h(x,m); scores=z[...,0,None]+z[:,None,:,1]
        val,ix=scores.masked_fill(~allowed,-1e5).flatten(1).max(-1)
        for i,(v,j) in enumerate(zip(val.tolist(),ix.tolist())):
            r=rows[len(answers)]; start,end=divmod(j,N);start-=r[1];end-=r[1]
            ans=norm(r[3][r[2][start][0]:r[2][end][1]]) if 0<=start<=end<len(r[2]) else ''
            answers.append((ans,v-float(z[i,0].sum())))
    return answers
def metrics(rows,pr):
    isok=[r['answer']==y for r,y in zip(rows,pr)]
    def agg(kind):
        ii=[i for i,r in enumerate(rows) if kind=='all' or r['kind']==kind]
        pairs=[i for i in ii if rows[i]['before'] is not None]
        return dict(n=len(ii),em=sum(isok[i] for i in ii),literal_present=sum(rows[i]['literal'] for i in ii),em_literal=sum(isok[i] and rows[i]['literal'] for i in ii),
                    paired_n=len(pairs),both=sum(isok[i] and isok[rows[i]['before']] for i in pairs),before_correct=sum(isok[rows[i]['before']] for i in pairs),
                    stale=sum(pr[i]==rows[rows[i]['before']]['answer'] for i in pairs) if kind=='changed' else None)
    return {k:agg(k) for k in ('all','first','changed','stable')}
def main():
    a=argparse.ArgumentParser();a.add_argument('--artifacts',type=Path,required=True);a.add_argument('--clark',type=Path,required=True);a.add_argument('--squad',type=Path,required=True);a.add_argument('--out',type=Path,default=Path('.'));a.add_argument('--seeds',nargs='+',type=int,default=[17,29,43]);args=a.parse_args()
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
    artifact=args.artifacts;args.out.mkdir(parents=True,exist_ok=True)
    tp=artifact/'nano-shared-corpus/tokenizer.json';tk=Tokenizer.from_file(str(tp));print('special',tk.get_added_tokens_decoder(),flush=True)
    tr,dv=sq(tk,args.squad);rows,meta=clark(tk,args.clark);print('prepared',len(tr),len(dv),len(rows),len(meta),flush=True)
    results=dict(protocol='Frozen COG-Liquid vs frozen matched GRU, train span head on SQuAD, lock before CLARK; open spans, top five selected without gold',squad_rows=[len(tr),len(dv)],clark_instances=len(meta),clark_passages=len(rows),torch=torch.__version__,tokenizer_sha256=sha(tp),squad_sha256=sha(args.squad),clark_hashes={n:sha(args.clark/n) for n in ('questions.csv','timestamp_to_questions.json','external_sources.json','property_to_results.csv')},arms={})
    for s in args.seeds:
        for arm in ('liquid','gru'):
            src=artifact/f'nano-{arm}-{s}'; receipt=json.loads((src/'receipt.json').read_text())
            ck=src/'checkpoint.pt'
            assert sha(ck)==receipt['checkpoint_sha256']
            ident=receipt['identity'];assert sha(tp)==ident['hashes']['tokenizer'] and sha(Path(__file__).parent/'model.py')==ident['source']['model.py']
            data=torch.load(ck,weights_only=True,map_location='cpu');assert data['identity']==ident
            m=Model(Config(**ident['config']));m.load_state_dict(data['model']);m.eval()
            start=time.monotonic();h,l,ep=fit(m,tr,dv,s)
            f=args.out/f'head-{arm}-{s}.pt';torch.save(h.state_dict(),f)
            y=read(m,h,rows)
            for agg in ('rank1','max_margin'):
                pr=[]
                for z in meta:
                    ii=[i for i in z['indices'] if i is not None]
                    pr.append((y[ii[0]] if agg=='rank1' else max((y[i] for i in ii),key=lambda v:v[1]))[0] if ii else '')
                key=f'{arm}-{s}-{agg}'; results['arms'][key]=dict(checkpoint=sha(ck),head=sha(f),squad_dev_loss=l,best_epoch=ep,metrics=metrics(meta,pr))
                with (args.out/f'pred-{key}.jsonl').open('w') as w:
                    for i,(z,p) in enumerate(zip(meta,pr)):
                        w.write(json.dumps({k:z[k] for k in ('q','cut','before','kind','literal','rank5')}|dict(em=p==z['answer'],stale=z['kind']=='changed' and z['before'] is not None and p==meta[z['before']]['answer'],prediction_sha256=digest(p)))+'\n')
            (args.out/'RESULTS.json').write_text(json.dumps(results,indent=2)+'\n')
            print(arm,s,round(time.monotonic()-start,1),results['arms'][key]['metrics'],flush=True)
if __name__=='__main__':main()
