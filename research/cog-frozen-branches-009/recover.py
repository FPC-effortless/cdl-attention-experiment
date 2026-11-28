"""Recover terminal checkpoints by deterministic replay and check all prior measurements."""
import json
import sys
from pathlib import Path
import torch

root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/"cog-english-acquisition-008"))
import curve

def recover(arm,seed,level,archive,target):
    original=curve.build_model
    captured=[]
    def construct(*args):
        model=original(*args)
        captured.append(model)
        return model
    curve.build_model=construct
    output=target.with_suffix(".replay")
    curve.run(arm,seed,level,output)
    with archive.open() as stream:
        assert json.loads(output.read_text())==json.load(stream)
    torch.save(captured[0].state_dict(),target)
    output.unlink()

if __name__=="__main__":
    arm,seed,level=sys.argv[1:4]
    recover(arm,int(seed),level,Path(sys.argv[4]),Path(sys.argv[5]))
