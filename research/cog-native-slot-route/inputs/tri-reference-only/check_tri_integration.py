"""Check the contextual-writer source seam on one real article, no training."""
import hashlib, inspect, json, textwrap, types
from pathlib import Path
import torch
import tri_parent as tri

p=Path(tri.__file__)
raw=p.read_bytes()
assert hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()=="5a0602df385663a169e853847c09a1fbe16cb914"
torch.set_num_threads(2)
reference=tri.build("17m","H"*12).eval()
patch=tri.build("17m","H"*12).eval()
assert all(torch.equal(v,patch.state_dict()[k]) for k,v in reference.state_dict().items())
fn=textwrap.dedent(inspect.getsource(tri.Native.forward))
old=("k=F.normalize(self.address(u),dim=-1);q=F.normalize(self.readaddr(u),dim=-1)\n"
     "    v=self.payload(u).tanh();gb=self.write(u).squeeze(-1).sigmoid().square()*role[...,0]")
new=("write_input=u+self.context_alpha*r if self.context_alpha else u\n"
     "    k=F.normalize(self.address(write_input),dim=-1);q=F.normalize(self.readaddr(u),dim=-1)\n"
     "    v=self.payload(write_input).tanh();gb=self.write(write_input).squeeze(-1).sigmoid().square()*role[...,0]")
assert fn.count(old)==1
namespace={}
exec(compile(fn.replace(old,new),"context_writer","exec"),vars(tri),namespace)
layer=patch.blocks[0]
layer.forward=types.MethodType(namespace["forward"],layer)
article=json.loads(Path("cog-slot-inputs/packed/dev.jsonl").open().readline())
data=article["text"].encode()
x=torch.tensor([list(data[:384])],dtype=torch.long)
with torch.inference_mode():
    layer.context_alpha=0.0
    base=reference(x);assert torch.equal(base,patch(x))
    layer.context_alpha=.5
    pred,s=patch(x,carry=True)
    _,carry=patch(x[:,:193],carry=True)
    tail,_=patch(x[:,193:],state=carry,carry=True)
    altered=x.clone();altered[:,193:]=x[:,193:].flip(1)
    future_error=(patch(altered)[:,:193]-pred[:,:193]).abs().max().item()
    stream_error=(pred[:,193:]-tail).abs().max().item()
    moved=(pred-base).abs().max().item()
    assert moved>1e-6 and future_error<2e-5 and stream_error<2e-5
report={"archive_status":"proposal, no checkpoints","parent_blob":"5a0602df385663a169e853847c09a1fbe16cb914",
 "article_id":article["id"],"article_sha256":hashlib.sha256(data).hexdigest(),
 "params":tri.count(patch),"prefix_bytes":384,"alpha_zero_exact":True,
 "context_effect_max_abs":moved,"stream_max_abs":stream_error,"future_input_max_abs":future_error,"optimizer_steps":0,
 "not_scientific_evaluation":True}
Path("cog-slot-inputs/TRI_SOURCE_PREFLIGHT.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report,indent=2))
