"""Load one complete COG 015 checkpoint without parent weights or corpus files."""
import argparse,hashlib,json
from pathlib import Path
import torch
from torch import nn
from sweep import old
from bank import WindowBank
from content import ContentCOG
from lagbank import LagBank

def load_checkpoint(root,seed,calibrated=False):
    root=Path(root);meta=json.loads((root/"manifest.json").read_text());info=meta["weights"][str(seed)]
    p=root/info["filename"]
    if hashlib.sha256(p.read_bytes()).hexdigest()!=info["sha256"]:raise ValueError("Checkpoint digest mismatch")
    state=torch.load(p,map_location="cpu",weights_only=True)
    if "base_filename" in info:
        base_root=root.parent/info.get("shared_variant","")
        base=base_root/info["base_filename"]
        if hashlib.sha256(base.read_bytes()).hexdigest()!=info["base_sha256"]:raise ValueError("Shared weight digest mismatch")
        parent=load_checkpoint(base_root,seed).state_dict() if "shared_variant" in info else torch.load(base,map_location="cpu",weights_only=True)
        state.update({name:parent[name] for name in info["shared"]})
    fam=meta["family"];model=old.build_model("C",seed)
    if fam=="bank":model=WindowBank(model,state["address.weight"].shape[0],seed)
    elif fam in ("content","boot"):
        model=ContentCOG(model,state["address.weight"].shape[0],seed,"restore.weight" not in state)
        if fam=="boot":model.native_gain=nn.Parameter(torch.ones(()))
    elif fam in ("lag","cond","lex","shape","spelling"):
        model=LagBank(model,state["addr.0.weight"].shape[0],seed)
        if "token_table.weight" in state:model.token_table=nn.Embedding(*state["token_table.weight"].shape)
        if "lex_table.weight" in state:
            model.lex_table=nn.Embedding.from_pretrained(torch.zeros_like(state["lex_table.weight"]),freeze=True)
            model.lex_context=nn.Conv1d(32,48,22,bias=False)
        if "shape_table.weight" in state:model.shape_table=nn.Embedding(*state["shape_table.weight"].shape)
        if fam=="spelling":model.complete_only=meta["complete_only"]
    elif fam!="native":raise ValueError(f"Unknown model family {fam}")
    model.load_state_dict(state,strict=True)
    if calibrated:
        t,offset=meta.get("optional_global_write_setting",(1,0))
        layer=getattr(model,"write",None)
        if layer is None:layer=getattr(model,"in_gate",None)
        if layer is not None:
            with torch.no_grad():layer.weight.mul_(t);layer.bias.mul_(t).add_(offset)
    return model.eval()
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("directory");ap.add_argument("seed",type=int);ap.add_argument("prompt");ap.add_argument("--calibrated",action="store_true")
    a=ap.parse_args();torch.set_num_threads(1);m=load_checkpoint(a.directory,a.seed,a.calibrated)
    with torch.inference_mode():print(int(m(torch.tensor([list(a.prompt.encode("utf-8"))]))[0,-1].argmax()))
