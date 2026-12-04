"""COG-BIND-022: source-faithful read-message interventions on trained 021.

The no-fit DEV diagnostic does NOT retrain. It tests whether original 021's
value predictions depend on the selected 2x8-dimensional retrieved messages.
'zero' eliminates these vectors, 'swap' exchanges them *after* query reads;
address scores, learned query interpretation, query update, recurrent state,
output heads, weights and optimizer are unchanged.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import torch
from torch.nn import functional as F
import models as old
from diagnose_frozen021 import read_verified_archive,checkpoint_for_seed,SEEDS
from bridge021 import evaluate_dev,make as make_bridge

class MessageMaskBlock(old.CogDirectBlock):
    def __init__(self,ff,variant):
        super().__init__(ff)
        if variant not in ("zero_messages","swap_messages"):
            raise ValueError("unknown intervention")
        self.variant=variant

    def query(self,state,query):
        updated,u,_=self.step(query,state)
        reads=F.normalize(self.readaddr(u).reshape(-1,2,self.kd),dim=-1)
        messages=torch.einsum("brk,bkv->brv",reads,updated["matrix"])
        if self.variant=="zero_messages":
            messages=torch.zeros_like(messages)
        else:
            messages=messages.flip(1)
        recurrent=updated["recurrent"]
        c=u+recurrent
        x=query+self.out(recurrent+self.combine(c).sigmoid()*self.direct(messages.flatten(-2)))
        return x+self.ff(self.norm2(x)),reads

def intervened_model(variant,seed):
    original=make_bridge("021_cog",seed)
    result=old.make_model("cog",seed,27)
    result.block=MessageMaskBlock(result.ff,variant)
    result.load_state_dict(original.state_dict(),strict=True)
    return result

def run(families=128):
    torch.set_num_threads(1)
    archive,manifest=read_verified_archive()
    data={"schema":"cog_bind_022.read_message_frozen_dev.v1",
          "status":"FROZEN_INFERENCE_ONLY_NO_TRAINING_NO_TEST",
          "archive_sha256":manifest["archive"]["sha256"],
          "seeds":list(SEEDS),"families":families,
          "views":"all five 021 DEV counterfactual views",
          "arms":["original","zero_messages","swap_messages"],
          "results":{}}
    for seed in SEEDS:
        weights,identity=checkpoint_for_seed(archive,manifest,seed)
        arms={}
        for arm in ("original","zero_messages","swap_messages"):
            model=make_bridge("021_cog",seed) if arm=="original" else intervened_model(arm,seed)
            model.load_state_dict(weights,strict=True)
            model.eval()
            panels={str(n):evaluate_dev(model,seed,"cpu",n,families) for n in (8,16)}
            arms[arm]=panels
            print(json.dumps({"seed":seed,"arm":arm,
                              "dev8":panels["8"]["strict_complete"],
                              "dev8_support":panels["8"]["base_support_pairs_correct"],
                              "dev16":panels["16"]["strict_complete"],
                              "dev16_support":panels["16"]["base_support_pairs_correct"],
                              "families":families}),flush=True)
        data["results"][str(seed)]={"checkpoint":identity,"arms":arms}
    return data

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--families",type=int,default=128)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if not 8<=args.families<=256:
        p.error("DEV-only family count out of range")
    result=run(args.families)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    temp=args.out.with_suffix(".tmp")
    temp.write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n")
    temp.replace(args.out)
    print(json.dumps({"finished":"FROZEN_INFERENCE_ONLY","family_size":args.families,
                      "test_access":False}),flush=True)
