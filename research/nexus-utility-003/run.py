import argparse, collections, difflib, hashlib, json, re, time, zipfile, sys
from pathlib import Path
import numpy as np
import sklearn
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

TOKEN=re.compile(r"\w+|[^\w\s]",re.UNICODE)
NUM=re.compile(r"\d")
H=2**16
hashed=HashingVectorizer(n_features=H, analyzer=str.split, alternate_sign=True, norm='l2',lowercase=False,dtype=np.float32)
def transform(a,b):
 A=TOKEN.findall(a); B=TOKEN.findall(b)
 al=[t.casefold() for t in A]; bl=[t.casefold() for t in B]
 changed=[[],[]]; adjs=[[],[]]; groups=0
 for op,i,j,k,l in difflib.SequenceMatcher(None,al,bl,autojunk=False).get_opcodes():
  if op=='equal': continue
  groups+=1;changed[0].extend(A[i:j]);changed[1].extend(B[k:l])
  adjs[0].extend(A[max(0,i-2):i]+A[j:j+2]);adjs[1].extend(B[max(0,k-2):k]+B[l:l+2])
 x,y=changed
 def n(ls):return [t for t in ls if NUM.search(t)]
 def up(ls):return sum(t[:1].isupper() for t in ls)
 def pu(ls):return sum(not any(c.isalnum() for c in t) for t in ls)
 frac=(len(x)+len(y))/max(1,len(A)+len(B))
 num=float(collections.Counter(n(x))!=collections.Counter(n(y)))
 f=[frac,num,len(A),len(B),len(x),len(y),abs(len(A)-len(B)),groups,len(n(x)),len(n(y)),up(x),up(y),pu(x),pu(y),float(a.casefold()==b.casefold()),float(collections.Counter(al)==collections.Counter(bl))]
 s=[]
 for prefix,words in zip(('old','new','around_old','around_new'), changed+adjs):
  words=[t.casefold() for t in words]
  s.extend(prefix+':'+t for t in words)
  s.extend(prefix+':'+m+'_'+n for m,n in zip(words,words[1:]))
 return f,' '.join(s)

def load(z, split):
 out=[]; ids=set(); pages=set(); revisions=set(); skipped=0
 for i,line in enumerate(z.open(f'vitaminc_flagging/{split}.jsonl')):
  r=json.loads(line)
  if not str(r.get('wiki_revision_id','')).isdigit() or not(r.get('sent_a','').strip() and r.get('sent_b','').strip()):
   skipped+=1;continue
  assert r['label'] in ('factual','not factual') and r['page']
  a,b=r['sent_a'],r['sent_b']
  assert r['case_id'] not in ids
  ids.add(r['case_id']); pages.add(r['page']); revisions.add(r['wiki_revision_id'])
  out.append((r['case_id'],a,b,r['label']=='factual',r['wiki_revision_id'],r['page']))
 return out,(ids,pages,revisions),skipped

def features(rows):
 pairs=[transform(a,b) for _,a,b,_,_,_ in rows]
 return np.array([f for f,_ in pairs]),hashed.transform([s for _,s in pairs]),np.array([y for _,_,_,y,_,_ in rows])
def stats(y,p):
 tp=int(np.sum(y&p)); fp=int(np.sum(~y&p)); fn=int(np.sum(y&~p)); tn=int(np.sum(~y&~p))
 return dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn),preserve=tn/(tn+fp),f1=2*tp/(2*tp+fp+fn))
def threshold(y,p):
 ind=np.argsort(-p,kind='stable'); s=p[ind]; ys=y[ind]
 ix=np.r_[np.flatnonzero(s[:-1]!=s[1:]),len(s)-1]; tp=np.cumsum(ys)[ix]; den=ix+1
 f1=2*tp/(int(sum(y))+den)
 qualifies=np.flatnonzero((tp/den>=.99)&(den>=50))
 if len(qualifies):
  k=max(qualifies,key=lambda k:(int(tp[k]),tp[k]/den[k]))
 else:k=int(np.argmax(f1))
 return float(s[ix[k]]),bool(len(qualifies))

def main():
 aa=argparse.ArgumentParser();aa.add_argument('archive');aa.add_argument('--out',default='output');args=aa.parse_args()
 out=Path(args.out);out.mkdir(exist_ok=True)
 z=zipfile.ZipFile(args.archive); train,dev,test=[load(z,s) for s in ('train','dev','test')]
 def pair(row):
  return hashlib.sha256(json.dumps(sorted(' '.join(t.casefold().split()) for t in row[1:3]),ensure_ascii=False).encode()).digest()
 def keys(rows):
  return tuple({k(r) for r in rows} for k in (lambda r:r[0],lambda r:r[5],lambda r:r[4],pair))
 all_rows=[v[0] for v in (train,dev,test)]
 keysets=[keys(rows) for rows in all_rows]
 cross=[set.union(*(keysets[i][j]&keysets[k][j] for i,k in ((0,1),(0,2),(1,2)))) for j in range(4)]
 def exclude(v):
  rows,_,skip=v
  clean=[r for r in rows if all(k not in c for k,c in zip((r[0],r[5],r[4],pair(r)),cross))]
  new=keys(clean)
  return clean,new,skip,len(rows)-len(clean)
 train,dev,test=map(exclude,(train,dev,test))
 assert all(not (x&y) for a,b in [(train,dev),(train,test),(dev,test)] for x,y in zip(a[1],b[1]))

 tf,tx,ty=features(train[0]); df,dx,dy=features(dev[0])
 compact=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=200,random_state=107)).fit(tf,ty)
 lexical=LogisticRegression(C=1,max_iter=200,random_state=107).fit(tx,ty)
 sc=compact[0]; cc=compact[1]
 np.savez_compressed(out/'parameters.npz',mean=sc.mean_,scale=sc.scale_,compact_coef=cc.coef_,compact_intercept=cc.intercept_,lexical_coef=lexical.coef_,lexical_intercept=lexical.intercept_)
 d=dict(always=np.ones(len(dy)),never=np.zeros(len(dy)),numeric=df[:,1],fraction=df[:,0],compact=compact.predict_proba(df)[:,1],lexical=lexical.predict_proba(dx)[:,1])
 cutoff={k:threshold(dy,d[k]) for k in ('fraction','compact','lexical')}
 cutoff.update(always=(.5,False),never=(.5,False),numeric=(.5,False))
 metadata=dict(splits={s:dict(rows=len(v[0]),pages=len(v[1][1]),revisions=len(v[1][2]),skipped=v[2],cross_split_removed=v[3]) for s,v in zip(('train','dev','test'),(train,dev,test))},cross_split_keys=dict(zip(('case','page','revision','text_pair'),map(len,cross))),thresholds=cutoff,sha256=hashlib.file_digest(open(args.archive,'rb'),'sha256').hexdigest(),numpy=np.__version__,sklearn=sklearn.__version__,python=sys.version)
 (out/'dev_lock.json').write_text(json.dumps(metadata,indent=2)+'\n')
 vf,vx,vy=features(test[0])
 scores=dict(always=np.ones(len(vy)),never=np.zeros(len(vy)),numeric=vf[:,1],fraction=vf[:,0],compact=compact.predict_proba(vf)[:,1],lexical=lexical.predict_proba(vx)[:,1])
 arr=np.random.default_rng(107).choice(len(vy),1000,replace=False)
 lat={}
 for k in scores:
  times=[]
  for i in arr:
   _,a,b,_,_,_=test[0][i]; start=time.perf_counter_ns()
   if k not in ('always','never'):
    f,s=transform(a,b)
    if k=='lexical':p=float(lexical.intercept_[0]+(hashed.transform([s])@lexical.coef_[0])[0])
    elif k=='compact':p=float(cc.intercept_[0]+(((np.array(f)-sc.mean_)/sc.scale_)@cc.coef_[0]))
    elif k=='numeric':p=f[1]
    else:p=f[0]
   times.append((time.perf_counter_ns()-start)/1000)
  lat[k]=dict(p50_us=float(np.median(times)),p95_us=float(np.percentile(times,95)))
 metrics={k:dict(dev=stats(dy,d[k]>=cutoff[k][0]),test=stats(vy,s>=cutoff[k][0]),test_ap=float(average_precision_score(vy,s)),timing=lat[k]) for k,s in scores.items()}
 summary=dict(metadata=metadata,metrics=metrics,parameter_bytes=dict(compact=sum(a.nbytes for a in (sc.mean_,sc.scale_,cc.coef_,cc.intercept_))+8,lexical=lexical.coef_.nbytes+lexical.intercept_.nbytes+8))
 with (out/'test_scores.jsonl').open('w') as fp:
  for i,(id,_,_,y,_,_) in enumerate(test[0]):
   fp.write(json.dumps(dict(id=id,factual=y,scores={k:float(a[i]) for k,a in scores.items()}),separators=(',',':'))+'\n')
 (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':
 with threadpool_limits(limits=1):main()
