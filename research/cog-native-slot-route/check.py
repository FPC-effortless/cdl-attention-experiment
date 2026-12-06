"""Implementation checks against actual native next-token entry point, not qualification."""
import argparse, hashlib, json
from pathlib import Path
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer
from checkpoint_adapter import build_reference, state_bytes, leaves
from slot_route import install, set_mix, stream as compact_stream

def main():
    p=argparse.ArgumentParser()
    p.add_argument("articles",type=Path); p.add_argument("tokenizer",type=Path)
    p.add_argument("--output",type=Path,default=Path("ENGINEERING.json"))
    a=p.parse_args()
    torch.set_num_threads(1);torch.manual_seed(8242)
    digest=hashlib.sha256(a.tokenizer.read_bytes()).hexdigest()
    if digest!="8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6":
        raise ValueError("Incorrect GPT-2 tokenizer file")
    tok=Tokenizer.from_file(str(a.tokenizer))
    article=next(json.loads(line) for line in a.articles.open() if len(json.loads(line)["text"])>3000)
    x=torch.tensor([tok.encode(article["text"]).ids[:129]])
    ref=build_reference().eval();m=install(build_reference()).eval()
    m.load_state_dict(ref.state_dict(),strict=True)
    same=lambda a,b: all(torch.equal(i,j) for i,j in zip(leaves(a),leaves(b),strict=True))
    with torch.inference_mode():
        base,s0=ref(x[:,:-1],carry=True)
        parity,s=m(x[:,:-1],carry=True)
        assert torch.equal(base,parity) and same(s0,s)
        set_mix(m,1.)
        full,st=m(x[:,:-1],carry=True)
        pre,s=m(x[:,:53],carry=True)
        post,end=m(x[:,53:-1],state=s,carry=True)
        stream=(full-torch.cat([pre,post],1)).abs().max().item()
        assert stream<2e-5
        assert max((i-j).abs().max().item() for i,j in zip(leaves(st),leaves(end),strict=True))<2e-5
        # Published writer uses only Local role/key/value plus the layer's payload map.
        # Changing read routes cannot change any of those slot records in this build.
        assert all(torch.equal(i[1][:,:8],j[1][:,:8]) for i,j in zip(s0[0],st[0],strict=True))
        assert state_bytes(s0)==state_bytes(st)
        for model, native_logits, native_state in ((ref,base,s0),(m,full,st)):
            held,ct=compact_stream(model,x[:,:-1])
            assert torch.equal(native_logits,held) and same(native_state,ct)
            assert state_bytes(ct)['unique_backing_storage_bytes']==8736
            nxt=x[:,-1:];raw_next=model(nxt,state=native_state)[0]
            compact_next=compact_stream(model,nxt,state=ct)[0][0]
            assert torch.equal(raw_next,compact_next)
        altered=x[:,:-1].clone(); altered[:,54:]=50256
        fut=m(altered)
        assert (full[:,:54]-fut[:,:54]).abs().max().item() < 2e-5
        assert not torch.equal(base,full), "candidate routing did not fire on input"
    m.train()
    z=m(x[:,:-1]);F.cross_entropy(z.flatten(0,1),x[:,1:].flatten()).backward()
    grad=[b.readaddr.weight.grad[:8].norm().item() for b in m.core.blocks]
    assert all(torch.isfinite(torch.tensor(grad))) and all(j>0 for j in grad)
    r=dict(article=article["id"],article_sha256=hashlib.sha256(article["text"].encode()).hexdigest(),
        tokenizer_sha256=digest,torch=torch.__version__,tokens=x.size(1)-1,
        parameter_count=sum(p.numel() for p in m.parameters()),native_logits_and_state_exact_at_mix0=True,
        writer_slot_records_equal=True,causal=True,chunk_max_logit_error=stream,
        state=state_bytes(st),compact_state=state_bytes(ct),compact_next_token_exact=True,read_router_grad_norms=grad,optimizer_steps=0,trained_accuracy_measured=False)
    a.output.write_text(json.dumps(r,indent=2)+"\n");print(json.dumps(r,indent=2))
if __name__=="__main__":main()
