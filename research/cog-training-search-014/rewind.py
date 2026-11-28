"""Test checkpoint dependence of the stalled seed with original initialization."""
import json,os
from concurrent.futures import ProcessPoolExecutor
import torch
import search as s
GROUPS=("none","local","first_block","second_block","all")
def run(label):
    seed=9731;m=s.build_model("C",seed);init=m.state_dict()
    old=torch.load(s.PARENT/"weights"/f"C-{seed}-even.pt",weights_only=True)
    prefix={"none":"__none__","local":"parent.local.","first_block":"parent.core.blocks.0.","second_block":"parent.core.blocks.1.","all":""}[label]
    m.load_state_dict({k:init[k] if k.startswith(prefix) else v for k,v in old.items()})
    recipe=json.loads((s.HERE/"selection.json").read_text())["chosen"]
    s.train_model(m,seed,recipe,256);torch.save(m.state_dict(),s.WEIGHTS/f"rewind-{label}.pt")
    return s.eval_model(m,seed,0)
if __name__=="__main__":
    torch.set_num_threads(1);s.CORP=s.load_corpus(os.environ.get("COG_CORPUS","trace_corpus"))
    with ProcessPoolExecutor(3) as ex:dev=dict(zip(GROUPS,ex.map(run,GROUPS)))
    best=max(GROUPS,key=lambda k:(dev[k]["strict"],dev[k]["binding"],-dev[k]["bpb"]))
    audit={}
    for label in dict.fromkeys(("none",best)):
        m=s.build_model("C",9731);m.load_state_dict(torch.load(s.WEIGHTS/f"rewind-{label}.pt",weights_only=True))
        audit[label]=s.eval_model(m,9731,1,True)
    (s.HERE/"rewind.json").write_text(json.dumps(dict(development=dev,best=best,audit=audit)))
