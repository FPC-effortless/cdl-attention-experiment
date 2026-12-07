"""CPU inference of a frozen public GPT-2 checkpoint, not COG evaluation."""
import argparse, hashlib, json, math, os, pathlib, re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
p=argparse.ArgumentParser()
p.add_argument('model',type=pathlib.Path)
p.add_argument('--threads',type=int,default=4)
a=p.parse_args()
torch.set_num_threads(a.threads)
torch.set_num_interop_threads(1)
model=AutoModelForCausalLM.from_pretrained(a.model,local_files_only=True,use_safetensors=True).eval()
tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
tok.pad_token=tok.eos_token
tok.padding_side='left'
root=pathlib.Path(__file__).resolve().parent
path=root/'pg19-validation-panel.json'
rows=json.loads(path.read_bytes())
arms=('original','unrelated','local')
marks=[]
with torch.inference_mode():
    for arm in arms:
        for off in range(0,len(rows),8):
            rr=rows[off:off+8]; texts=[r[arm] for r in rr]
            stack=tok(texts,padding=True,return_tensors='pt')
            out=model.generate(**stack,max_new_tokens=8,do_sample=False,pad_token_id=tok.eos_token_id)
            pred=tok.batch_decode(out[:,stack.input_ids.shape[1]:],skip_special_tokens=True,clean_up_tokenization_spaces=False)
            for case,y in zip(rr,pred):
                m=re.match(r"\s*([A-Za-z]+)(?=[^A-Za-z]|$)",y)
                # Require an emitted delimiter; a truncation mid-word is not exact.
                ok=bool(m and m.end()<len(y) and m.group(1)==case['target'])
                marks.append({'book_id':case['book_id'],'arm':arm,'exact':ok})
        print(arm,sum(x['exact'] for x in marks if x['arm']==arm),len(rows),flush=True)
result={'panel_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'model_sha256':hashlib.file_digest((a.model/'model.safetensors').open('rb'),'sha256').hexdigest(),'per_book':marks}
(root/'positive-control.json').write_text(json.dumps(result,indent=2)+'\n')
