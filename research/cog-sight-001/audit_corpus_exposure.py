"""Data-only audit of the exact earlier WikiText training stream. No fitting.
Reference tokenizer is fixed, not the native byte tokenizer."""
import argparse,hashlib,json,importlib.metadata
from pathlib import Path
import numpy as np
from datasets import load_dataset
import tiktoken
REV="b08601e04326c79dfdd32d625aee71d232d685c3"
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    ds=load_dataset('Salesforce/wikitext','wikitext-103-raw-v1',revision=REV,split='train')
    enc=tiktoken.get_encoding('cl100k_base')
    stream=bytearray();counts=[];tokens=0;seen=set();dupe_rows=0;dupe_bytes=0;blank=0
    for row in ds:
        s=row['text']+'\n';b=s.encode('utf-8');stream.extend(b);counts.append(len(b));tokens+=len(enc.encode_ordinary(s))
        h=hashlib.sha256(b).digest()
        if h in seen:dupe_rows+=1;dupe_bytes+=len(b)
        seen.add(h);blank+=int(not row['text'].strip())
    result={'dataset_revision':REV,'split':'train','rows':len(counts),'bytes':len(stream),'sha256':hashlib.sha256(stream).hexdigest(),'blank_rows':blank,'exact_duplicate_rows_after_first':dupe_rows,'duplicate_row_bytes_after_first':dupe_bytes,'row_bytes_quantiles':np.quantile(counts,[0,.25,.5,.75,.95,.99,1]).tolist(),'reference_encoding':'cl100k_base','tiktoken_version':importlib.metadata.version('tiktoken'),'reference_rowwise_tokens':tokens,'bytes_per_reference_token_rowwise':len(stream)/tokens,'notes':'Rowwise reference tokenization resets at row boundaries; not exact continuous-stream BPE. Native tokens are bytes. Exact duplicate row count is not document deduplication.'}
    exposure=[]
    for seed in [17,29,43]:
        rng=np.random.default_rng(seed+100000);starts=rng.integers(0,len(stream)-512,size=(1024,4),dtype=np.int64).reshape(-1)
        digest=hashlib.sha256(starts.astype('<i8').tobytes()).hexdigest()
        spans=sorted((int(s)+1,int(s)+513) for s in starts);u=0;lo,hi=spans[0]
        for left,right in spans[1:]:
            if left<=hi:hi=max(hi,right)
            else:u+=hi-lo;lo,hi=left,right
        u+=hi-lo
        valid_bytes=valid_tokens=invalid=0
        for start in starts:
            b=bytes(stream[int(start)+1:int(start)+513])
            try:s=b.decode('utf-8',errors='strict')
            except UnicodeDecodeError:invalid+=1;continue
            valid_bytes+=len(b);valid_tokens+=len(enc.encode_ordinary(s))
        exposure.append({'seed':seed,'sample_sha256':digest,'target_presentations':len(starts)*512,'distinct_target_byte_positions':u,'repeated_target_presentations':len(starts)*512-u,'fraction_stream_positions_seen':u/len(stream),'reference_valid_window_bytes':valid_bytes,'reference_valid_window_tokens':valid_tokens,'invalid_utf8_windows_excluded':invalid,'valid_window_bytes_per_reference_token':valid_bytes/valid_tokens})
    result['exposure']=exposure
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':main()
