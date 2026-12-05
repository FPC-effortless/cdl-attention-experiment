"""Regenerate the exact audited DWIE training input from its pinned public mirror."""
import argparse, hashlib, json, urllib.request
from pathlib import Path
import pyarrow.parquet as pq
URL="https://huggingface.co/datasets/DFKI-SLT/DWIE/resolve/4c7962803a9764b8ea5672dfcfbf3b0d62a77877/Task_1/train-00000-of-00001.parquet"
MIRROR="03fd09eda0e5e817a194d85c10d513f0952f0b5596d0f421f50ef5d7a0011b26"
EXPECTED="e9d2c7b377c1fe4e5197243a8fac6e89b81137ff28cc6efaac528f82bda3c226"
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--audit',type=Path,default=Path('evidence/AUDIT.json'));p.add_argument('--out',type=Path,default=Path('data/LOCAL_DWIE.jsonl'));p.add_argument('--parquet',type=Path,default=Path('public-dwie.parquet'));a=p.parse_args()
 audit=json.loads(a.audit.read_text());assert audit['local_training_sha256']==EXPECTED
 if not a.parquet.exists():
  with urllib.request.urlopen(URL,timeout=30) as r: b=r.read(16000000)
  if sha(b)!=MIRROR:raise ValueError('DWIE parquet digest mismatch')
  a.parquet.write_bytes(b)
 assert sha(a.parquet.read_bytes())==MIRROR
 keep=[x for x in audit['rows'] if x['excluded'] is None]
 table=pq.read_table(a.parquet,columns=['id','content'],filters=[('id','in',[x['id'] for x in keep])]).to_pylist()
 lookup={r['id']:r['content'] for r in table}
 out=[]
 for r in keep:
  t=lookup[r['id']]
  assert sha(t.encode())==r['source_sha256'],r['id']
  out.append(json.dumps(dict(id=r['id'],fold=r['fold'],text=t),ensure_ascii=False)+'\n')
 payload=''.join(out).encode()
 assert len(out)==673 and sha(payload)==EXPECTED
 a.out.parent.mkdir(parents=True,exist_ok=True)
 a.out.write_bytes(payload)
 print('CORPUS_VERIFIED',len(out),len(payload),sha(payload),flush=True)
if __name__=='__main__':main()
