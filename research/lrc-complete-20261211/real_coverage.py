"""Full SQuAD development retrieval coverage; lexical control, not trained LRC."""
import json,re,time,hashlib,platform,statistics
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import MiniBatchKMeans
from sklearn.random_projection import SparseRandomProjection
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
def load(path):
 obj=json.loads(Path(path).read_text());sentences=[];questions=[];groups=[];gold=[]
 for article in obj['data']:
  for p in article['paragraphs']:
   context=p['context']; spans=[];start=0
   for m in re.finditer(r'(?<=[.!?])\s+(?=[A-Z"\(])',context):spans.append((start,m.start()));start=m.end()
   spans.append((start,len(context)));ids=[]
   for a,b in spans:
    ids.append(len(sentences));sentences.append(context[a:b])
   for q in p['qas']:
    support=set()
    for ans in q['answers']:
     a=ans['answer_start'];b=a+len(ans['text'])
     support.update(ids[i] for i,(s,e) in enumerate(spans) if s<=a and b<=e)
    questions.append(q['question']);groups.append(ids);gold.append(support)
 return sentences,questions,groups,gold

def main():
 train,_,_,_=load('/tmp/squad-train.json');docs,questions,groups,gold=load('/tmp/squad-dev.json')
 vec=TfidfVectorizer(lowercase=True,ngram_range=(1,2),max_features=100000,sublinear_tf=True,dtype=np.float32)
 t=time.perf_counter();vec.fit(train);D=vec.transform(docs);Q=vec.transform(questions);prep=time.perf_counter()-t
 result={'scope':'Authentic SQuAD v1.1 full development corpus, fixed lexical control; NOT LRC/MemNet answer benchmark','train_sentences':len(train),'dev_sentences':len(docs),'questions':len(questions),'answer_crosses_sentence_boundary':sum(not x for x in gold),'input_sha256':{p:hashlib.sha256(Path('/tmp/squad-'+p+'.json').read_bytes()).hexdigest() for p in ('train','dev')},'fit_encode_seconds':prep,'cpu':platform.processor(),'panels':[]}
 # Every question; original paragraph plus deterministic corpus distractors.
 for size in (16,64,256,1024,4096):
  rng=np.random.default_rng(121100+size);dense_hits=0;coverage={k:0 for k in (2,4,8,16)};lat=[];counts=[]
  for i,q in enumerate(questions):
   ids=list(groups[i]);chosen=set(ids)
   while len(ids)<min(size,len(docs)):
    j=int(rng.integers(len(docs)))
    if j not in chosen:chosen.add(j);ids.append(j)
   ids=np.asarray(ids);t=time.perf_counter_ns();scores=(D[ids]@Q[i].T).toarray().ravel();rank=np.argsort(-scores,kind='stable');lat.append((time.perf_counter_ns()-t)/1e6);counts.append(len(ids))
   dense_hits+=int(int(ids[rank[0]]) in gold[i])
   for k in coverage:coverage[k]+=bool(set(ids[rank[:k]])&gold[i])
  row={'nominal_records':size,'actual_max_records':max(counts),'n':len(questions),'top1_support_accuracy':dense_hits/len(questions),'topk_gold_candidate_coverage':{str(k):v/len(questions) for k,v in coverage.items()},'score_rank_median_ms':statistics.median(lat),'score_rank_p95_ms':float(np.quantile(lat,.95)),'scope':'TFIDF gather+all-candidate scoring+full sort, prepared sparse vectors; NOT bounded query work'}
  result['panels'].append(row);(OUT/'real_coverage.json').write_text(json.dumps(result,indent=2));print(json.dumps(row),flush=True)
if __name__=='__main__':main()
