"""Create a shared, byte-fallback BPE tokenizer and uint16 streams from local JSONL.
Input rows require a text field. Source manifests/deduplication and split isolation are caller responsibilities.
"""
import argparse,hashlib,json,os
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer,models,pre_tokenizers,decoders,trainers

def rows(p):
    with open(p,encoding='utf-8') as f:
        for line in f:
            x=json.loads(line)['text'];assert isinstance(x,str);yield x

def main():
    p=argparse.ArgumentParser();p.add_argument('--train',required=True);p.add_argument('--valid',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    t=Tokenizer(models.BPE(unk_token='<unk>'));t.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False);t.decoder=decoders.ByteLevel();t.train_from_iterator(rows(a.train),trainer=trainers.BpeTrainer(vocab_size=4096,initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),special_tokens=['<unk>','<eos>']));assert t.get_vocab_size()<=4096;t.save(str(a.out/'tokenizer.json'));eos=t.token_to_id('<eos>')
    stats={}
    for label,src in [('train',a.train),('valid',a.valid)]:
        n=0;docs=0;h=hashlib.sha256()
        with (a.out/(label+'.bin')).open('wb') as f:
            for text in rows(src):
                ids=t.encode(text).ids+[eos];b=np.asarray(ids,dtype='<u2').tobytes();f.write(b);h.update(b);n+=len(ids);docs+=1
        stats[label]=dict(input_path=src,tokens=n,documents=docs,token_sha256=h.hexdigest())
    (a.out/'manifest.json').write_text(json.dumps(dict(streams=stats,vocab=t.get_vocab_size(),note='Input provenance, rights, deduplication and train/validation isolation require independent verification.'),indent=2))
if __name__=='__main__':main()
