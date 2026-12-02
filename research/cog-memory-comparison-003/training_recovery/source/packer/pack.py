"""Stream raw pinned UTF-8 bytes through exact hashing and canonical BPE packing."""
import argparse, hashlib, json, os, sys
from pathlib import Path
from tokenizers import Tokenizer
import numpy as np
p=Path(__file__).resolve().parent
C=128
TRAIN='c5cf5e22ff13614e830afbe61a99fbcbe8bcb7dd72252b989fa1117a368d401f'
VAL='94e431816c4cce81ff71e4408ff8d3bda9a42e8d2663986697c3954288cb38b4'
T='f6ed3d307010c244c22aeffbde05f419cf277c23e64cf98b673cac5449cfeff5'
DELIM=b'<|endoftext|>'; EOS=50256
def key(s):return hashlib.sha256(' '.join(s.split()).encode()).hexdigest()
def filehash(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def stories(f,hash):
 b=b''
 while chunk:=f.read(4<<20):
  hash.update(chunk); parts=(b+chunk).split(DELIM); b=parts.pop();yield from parts
 if b:yield b
def main():
 a=argparse.ArgumentParser()
 a.add_argument('--valid',required=True);a.add_argument('--dest',required=True);a.add_argument('--smoke',action='store_true'); args=a.parse_args()
 f=Path(args.valid); assert filehash(f)==VAL and filehash(p/'tokenizer.json')==T
 tok=Tokenizer.from_file(str(p/'tokenizer.json'))
 if tok.token_to_id(DELIM.decode())!=EOS:raise ValueError('bad boundary marker')
 strings=[x.strip() for x in f.read_text().split(DELIM.decode()) if x.strip()]
 vh=set(map(key,strings))
 h=hashlib.sha256(); t=hashlib.sha256(); n=0; k=0; skipped=0; sid=0
 base=Path(args.dest); base.mkdir(parents=True,exist_ok=True)
 out=base/'stream.u16'; part=base/'stream.u16.partial'
 if out.exists() and (base/'manifest.json').exists():raise ValueError('already packed')
 with part.open('wb') as z:
  bucket=[]
  def emit():
   nonlocal k,n
   if not bucket:return
   a=tok.encode_batch_fast(bucket,add_special_tokens=False)
   flat=np.fromiter((i for o in a for i in [*o.ids,EOS]),dtype='<u2')
   n+=len(flat); k+=len(bucket);raw=flat.tobytes();t.update(raw);z.write(raw);bucket.clear()
  for rec in stories(sys.stdin.buffer,h):
   s=rec.decode('utf-8').strip()
   if not s:continue
   if key(s) in vh:skipped+=1;continue
   bucket.append(s);sid+=1
   if len(bucket)>=2048:emit()
   if sid%131072==0:print('packed stories',sid,'tokens',n,flush=True)
  emit()
 if not args.smoke and h.hexdigest()!=TRAIN:raise ValueError(f'publisher checksum mismatch {h.hexdigest()}, not a full replay')
 assert n>1
 prior=json.loads((p.parent/'cog_tinystories_scratch_001'/'DATA.json').read_text())['eval_ids']
 reserve=set(json.loads((p.parent/'cog_tinystories_next'/'RESERVED_STORY_IDS.json').read_text())['reserved'])
 used=set();dev=[];final=[]; ids={'dev':[],'final':[]}
 rng=np.random.default_rng(8240)
 for j in rng.permutation(len(strings)):
  s=strings[j];id=key(s)
  if id in used or id in prior:continue
  kind='final' if id in reserve else 'dev';arr=final if kind=='final' else dev
  if len(arr)>=(384 if kind=='final' else 192):continue
  v=tok.encode(s).ids
  if len(v)<C+1:continue
  j=int(rng.integers(0,len(v)-C));arr.append(v[j:j+C+1]);used.add(id);ids[kind].append(id)
  if len(final)==384 and len(dev)==192:break
 assert len(final)==384 and len(dev)==192,(len(final),len(dev))
 for k0,v in [('dev',dev),('final',final)]:np.save(base/f'{k0}.npy',np.asarray(v,dtype='<u2'),allow_pickle=False)
 manifest=dict(smoke=args.smoke,raw=h.hexdigest(),validation=VAL,tokenizer=T,packed_sha256=t.hexdigest(),stories=k,validation_overlap_exclusions=skipped,tokens=n,supervised_targets=n-1,context=C,ids=ids,dev_sha256=filehash(base/'dev.npy'),final_sha256=filehash(base/'final.npy'))
 os.replace(part,out)
 (base/'manifest.json.tmp').write_text(json.dumps(manifest,indent=2));os.replace(base/'manifest.json.tmp',base/'manifest.json')
 print({k:v for k,v in manifest.items() if k!='ids'},flush=True)
if __name__=='__main__':main()
