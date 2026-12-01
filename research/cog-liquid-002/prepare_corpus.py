"""Immutable TinyStories preparation: shared tokenizer, exact budget, exact document dedup."""
import hashlib,json,unicodedata,os
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi,hf_hub_download
from tokenizers import Tokenizer,models,pre_tokenizers,decoders,trainers
REPO='roneneldan/TinyStories'; REV='6d02f92'; TARGET=33996800+1; VALID=262144+1
TRAIN=['data/train-00000-of-00004-2d5a1467fff1081b.parquet','data/train-00001-of-00004-5852b56a2bd28fd9.parquet','data/train-00002-of-00004-a26307300439e943.parquet','data/train-00003-of-00004-d243063613e5a057.parquet']; VAL='data/validation-00000-of-00001-869c898b519ad725.parquet'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def key(s):return hashlib.sha256(' '.join(unicodedata.normalize('NFKC',s).casefold().split()).encode()).digest()
def main():
 out=Path('data');out.mkdir(exist_ok=False);revision=HfApi().dataset_info(REPO,revision=REV).sha; assert revision.startswith(REV)
 sources={}; counts={'validation_duplicates':0,'train_duplicates_or_val_overlap':0}
 def docs(name):
  p=hf_hub_download(REPO,name,repo_type='dataset',revision=revision);sources[name]=sha(p)
  for batch in pq.ParquetFile(p).iter_batches(batch_size=1024,columns=['text']):
   for s in batch.column(0).to_pylist():
    if isinstance(s,str) and s.strip():yield s
 val=[];vseen=set()
 for s in docs(VAL):
  k=key(s)
  if k in vseen:counts['validation_duplicates']+=1;continue
  vseen.add(k);val.append(s)
 seen=set()
 def train_docs():
  for name in TRAIN:
   for s in docs(name):
    k=key(s)
    if k in vseen or k in seen:counts['train_duplicates_or_val_overlap']+=1;continue
    seen.add(k);yield s
 gen=train_docs();initial=[]
 for _ in range(20000):initial.append(next(gen))
 t=Tokenizer(models.BPE(unk_token='<unk>'));t.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False);t.decoder=decoders.ByteLevel();t.train_from_iterator(initial,trainer=trainers.BpeTrainer(vocab_size=4096,initial_alphabet=sorted(pre_tokenizers.ByteLevel.alphabet()),special_tokens=['<unk>','<eos>']));assert t.get_vocab_size()==4096;t.save(str(out/'tokenizer.json'));eos=t.token_to_id('<eos>')
 from itertools import chain
 def encode(name,items,limit):
  n=0;nd=0; doc_hash=hashlib.sha256();file=out/(name+'.bin')
  with file.open('wb') as f:
   for s in items:
    ids=t.encode(s).ids+[eos];take=min(len(ids),limit-n);f.write(np.asarray(ids[:take],dtype='<u2').tobytes());doc_hash.update(key(s));n+=take;nd+=1
    if n==limit:break
  assert n==limit,(name,n,limit);return {'tokens':n,'documents':nd,'document_key_sequence_sha256':doc_hash.hexdigest(),'token_sha256':sha(file),'final_document_truncated':take<len(ids)}
 streams={'valid':encode('valid',val,VALID),'train':encode('train',chain(initial,gen),TARGET)}
 manifest=dict(dataset=REPO,revision=revision,license='cdla-sharing-1.0',corpus='synthetically generated English short stories; not broad general language',source_sha256=sources,streams=streams,tokenizer_sha256=sha(out/'tokenizer.json'),tokenizer_training_docs=len(initial),dedup='NFKC casefold whitespace exact normalized document hash; full validation split excluded from train; near duplicates not screened',validation_unique_docs=len(vseen),counts=counts)
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
