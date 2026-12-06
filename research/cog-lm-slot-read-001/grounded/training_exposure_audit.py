"""Replay the frozen real-text draws; no training or test-set access."""
import argparse, collections, hashlib, json, zipfile
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer, __version__ as tokenizers_version
import foundation as f
import foundation_next as n
import whole_passages_data as w

def digest(p):
    with p.open("rb") as h:
        return hashlib.file_digest(h, 'sha256').hexdigest()

def coverage(rows,pool):
    intervals=collections.defaultdict(list)
    for i,j,L in rows:
        assert 0<=j<len(pool[i][1])-L
        intervals[i].append((j+1,j+L+1))
    unique=0
    for spans in intervals.values():
        end=0
        for a,b in sorted(spans):
            unique+=max(0,b-max(a,end))
            end=max(end,b)
    presented=sum(L for _,_,L in rows)
    repeated=presented-unique
    return dict(windows=len(rows),documents=len(intervals),target_presentations=presented,
                unique_target_positions=unique,repeated_target_presentations=repeated,
                repeat_fraction=repeated/presented,corpus_fraction=unique/sum(len(v) for _,v in pool))

def copies(pool):
    hashes=collections.Counter(hashlib.sha256(v).digest() for _,v in pool)
    return sum(c-1 for c in hashes.values())

def reference(pool,path):
    tok=Tokenizer.from_file(str(path))
    ii=np.random.default_rng(947288).choice(len(pool),size=min(2048,len(pool)),replace=False)
    xx=np.asarray([len(pool[i][1]) for i in ii])
    yy=[]
    for k in range(0,len(ii),64):
        enc=tok.encode_batch([pool[i][1].decode('utf-8') for i in ii[k:k+64]],add_special_tokens=False)
        yy.extend(map(len,enc))
    yy=np.asarray(yy)
    r=np.random.default_rng(947289)
    jj=r.integers(len(xx),size=(2000,len(xx)))
    ci=np.quantile(xx[jj].sum(axis=1)/yy[jj].sum(axis=1),[.025,.975]).tolist()
    return dict(documents=len(ii),seed=947288,bytes=int(xx.sum()),tokens=int(yy.sum()),
                bytes_per_token=float(xx.sum()/yy.sum()),bootstrap_ci=ci,tokenizer_sha256=digest(path))

def timings(path,stage,field,step_plan,draw):
    with zipfile.ZipFile(path) as z:
        records={}
        for arm in ('cog','attention'):
            rows=[]
            for i,k in enumerate(step_plan):
                q=json.loads(z.read(f'{arm}-{k}.json'))
                assert (q['arm'],q['step'],q['meta']['draw'])==(arm,k,draw)
                assert not q.get('smoke') and 'RTX PRO 6000' in q['device']
                rows.append(dict(end=k,start=q['from_step'],seconds=q[field],bits_per_byte=q['summary']['bpb'],params=q['params']))
            contiguous=all(x['start']==(step_plan[i-1] if i else 0) for i,x in enumerate(rows))
            records[arm]=dict(segments=rows,continuous_receipts=contiguous,
                              recorded_seconds=sum(x['seconds'] for x in rows))
    return dict(stage=stage,receipt_sha256=digest(path),arms=records)

def main():
    p=argparse.ArgumentParser()
    for k in ('wiki','dwie','manifest','tokenizer','out'):
        p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    manifest=json.loads(a.manifest.read_bytes())
    assert digest(a.wiki)==w.WIKI_TRAIN and digest(a.dwie)==manifest['dwie_sha256']
    wiki=f.docs(a.wiki); pool=[x for x in wiki if len(x[1])>f.L]; dwie=w.docs(a.dwie); both=pool+dwie
    assert len(set(k for k,_ in both))==len(both)
    lens=np.array([len(v)-f.L for _,v in pool],dtype=np.int64)
    rng=np.random.default_rng(9301); ids=rng.choice(len(pool),p=lens/lens.sum(),size=(1200,f.B))
    offsets=np.asarray([[rng.integers(lens[i]) for i in row] for row in ids])
    assert hashlib.sha256(np.stack([ids,offsets]).astype('<i8').tobytes()).hexdigest()=='856f1268b130550e3e5fb11b3504ebb346235553bc9ed0ed658f1b569b981dca'
    origin=[(int(i),int(j),f.L) for i,j in zip(ids.ravel(),offsets.ravel())]
    one=f.batches(pool);two=n.next_draw(pool)
    assert n.hash_draw(one)==n.DRAW and n.hash_draw(two)=='e70942ac329ad1c3af85f3c5877a7100c32f6005a26321baf9f8f3e8acc8fea1'
    excl=set(manifest['excluded_ids'])
    three,bank=w.make_draw([(k,b'' if k in excl else v) for k,v in both],set(one)|set(two))
    assert n.hash_draw(three)==manifest['draw_sha256'] and bank==manifest['named_pool']
    x=[(*p,f.L) for p in one];y=[(*p,f.L) for p in two];z=[(*p,w.L) for p in three]
    nwi=len(pool); z1=[p for p in z if p[0]<nwi];z2=[(i-nwi,j,L) for i,j,L in z if i>=nwi]
    r=dict(corpus_hashes=dict(wiki=digest(a.wiki),dwie=digest(a.dwie)),software=dict(numpy=np.__version__,tokenizers=tokenizers_version),
           admitted=dict(wiki_all_records=len(wiki),wiki_records=nwi,wiki_all_bytes=sum(len(v) for _,v in wiki),
                         wiki_bytes=sum(len(v) for _,v in pool),dwie_records=len(dwie),dwie_bytes=sum(len(v) for _,v in dwie),
                         wiki_duplicate_exact_documents=copies(pool),dwie_duplicate_exact_documents=copies(dwie)),
           coverage=dict(original_tri=coverage(origin,pool),full_lineage=coverage(origin+x+y,pool),full_lineage_with_planned=coverage(origin+x+y+z,both),foundation_001=coverage(x,pool),foundation_002=coverage(y,pool),completed=coverage(x+y,pool),
                         planned_wiki=coverage(z1,pool),planned_dwie=coverage(z2,dwie),planned_cumulative=coverage(x+y+z,both)),
           starts=dict(completed_cross_stage_overlap=len(set(one)&set(two)),planned_overlap_with_foundation=len((set(one)|set(two))&set(three))),
           reference=dict(wiki=reference(pool,a.tokenizer),dwie=reference(dwie,a.tokenizer)),
           gpu_receipts=[timings(Path('foundation-final-receipts.zip'),'foundation_001','train_seconds',[300,900,1800],n.DRAW),
                         timings(Path('COG-LM-FOUNDATION-002-final-receipts.zip'),'foundation_002','training_seconds_this_segment',[300,900,1600,2400],n.hash_draw(two))])
    a.out.write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps(r))
if __name__=='__main__':main()
