"""Frozen native continuation: repeated answer spans in real SQuAD paragraphs."""
import argparse, collections, hashlib, io, json, math, random, re, statistics, zipfile
from pathlib import Path
import torch
import grounded_train as g
import tri_parent as tri

FOUNDATION='022e3b5e78247731529e0b1217cbb58e1ecb99dff9e98e7d2995f9b2ba612be1'
FINAL='59cd591471b7c534e847bd5cc6ca48e63d0abc0fba59f76ed95a6439274c60fa'
WEIGHTS={'cog':'1d6625fa1b1f1cbb3c7ea69a2c615df4c69e597a6894aa21da28b7c014dccb3b','attention':'26cdb06b5bd8500471dbf68b2c05ace2f7d585f7766ebeb023ea781bfffb2e23'}
WORD=rb'[A-Za-z0-9]'
LOCAL=64

def panel(source):
    assert g.sha(source)==g.SOURCES['dev-v1.1.json'][1]
    docs=[]
    for article in json.loads(source.read_bytes())['data']:
        for p in article['paragraphs']:
            docs.append((article['title'],p['context'].encode(),p))
    cand=[]
    for title,raw,p in docs:
        found=[]
        for q in p['qas']:
            for a in q['answers']:
                span=a['text'].encode()
                if not re.fullmatch(rb"[A-Za-z0-9][A-Za-z0-9 .,'-]{3,22}[A-Za-z0-9]",span):continue
                if not (128<=len(prefix:=p['context'][:a['answer_start']].encode())<=511):continue
                if not raw.startswith(span,len(prefix)):continue
                if re.match(WORD,raw[len(prefix)+len(span):]):continue
                pat=rb'(?<![A-Za-z0-9])'+re.escape(span)+rb'(?![A-Za-z0-9])'
                if not re.search(pat,prefix[:-LOCAL],re.I) or re.search(re.escape(span),prefix[-LOCAL:],re.I):continue
                cid=g.digest(prefix+b'\0'+span)
                found.append((cid,title,prefix,span))
        if found:cand.append(min(found))
    cap=collections.Counter()
    rows=[]
    for cid,title,prefix,span in sorted(set(cand)):
        if cap[title]>=4:continue
        cut=len(prefix)-LOCAL
        other=next((v[:cut] for t,v,_ in sorted(docs,key=lambda d:g.digest(cid.encode()+d[1])) if t!=title and len(v)>=cut and span.lower() not in v[:cut].lower() and (len(v)==cut or v[cut]&192!=128)),None)
        if other is None:continue
        assert prefix[-LOCAL:]==(other+prefix[-LOCAL:])[-LOCAL:] and len(other)==cut
        rows.append((cid,title,span,dict(full=prefix,foil=other+prefix[-LOCAL:],local=prefix[-LOCAL:])))
        cap[title]+=1
    assert len(rows)>=24 and len(cap)>=8
    return rows

@torch.inference_mode()
def score(m, prefix, span, dev):
    # Score a reference only in a separate teacher-forced pass.
    seq=prefix+span
    z=m(g.enc([seq[:-1]],dev))[0,len(prefix)-1:]
    logp=z.float().log_softmax(-1).gather(1,torch.tensor(list(span),device=dev)[:,None])
    bpb=-logp.mean().item()/math.log(2)
    z,s=m(g.enc([prefix],dev),carry=True)
    generated=bytearray()
    for i in range(len(span)+1):
        t=z[:,-1,:].argmax(-1)
        v=t.item()
        if v>255:break
        generated.append(v)
        if i<len(span):z,s=m(t[:,None],state=s,carry=True)
    got=bytes(generated)
    return dict(span_bpb=bpb,exact=got.startswith(span) and not re.match(WORD,got[len(span):]),output_sha256=g.digest(got))

def run(a):
    torch.set_num_threads(2)
    rows=panel(a.dev)
    if a.receipts:assert g.sha(a.receipts)==FINAL
    if a.admission_only:
        print(json.dumps(dict(eligible=len(rows),articles=len({r[1] for r in rows}),ids_sha256=g.digest(''.join(r[0] for r in rows).encode()))));return
    a.out.mkdir(parents=True,exist_ok=True)
    for arm,layout in [('cog','H'),('attention','A')]:
        weights=a.weights/f'{arm}-1800.pt'
        h=g.sha(weights)
        assert h==WEIGHTS[arm]
        if a.receipts:
            with zipfile.ZipFile(a.receipts) as z: assert json.loads(z.read(f'{arm}-1800.json'))['checkpoint_sha256']==h
        p=torch.load(weights,weights_only=True,map_location='cpu')
        assert p['meta']['code']==FOUNDATION and (p['arm'],p['step'])==(arm,1800)
        m=tri.build('17m',layout*12,9301)
        m.load_state_dict(p['model'],strict=True)
        del p
        m.to(a.device).eval()
        results=[dict(id=cid,article_id=g.digest(title.encode()),target_bytes=len(span),scores={k:score(m,x,span,a.device) for k,x in prompts.items()}) for cid,title,span,prompts in rows]
        summary={k:dict(exact=sum(r['scores'][k]['exact'] for r in results),mean_span_bpb=statistics.mean(r['scores'][k]['span_bpb'] for r in results)) for k in ('full','foil','local')}
        g.put(a.out/f'{arm}.json',dict(arm=arm,n=len(rows),dev_sha256=g.sha(a.dev),checkpoint_sha256=h,code_sha256=g.sha(Path(__file__)),summary=summary,rows=results))
        print(arm,len(rows),json.dumps(summary),flush=True)
        del m

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dev',type=Path,required=True)
    p.add_argument('--receipts',type=Path)
    p.add_argument('--weights',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--admission-only',action='store_true')
    run(p.parse_args())
