"""Evaluate the complete-cube probe on existing, hash-verified COG checkpoints."""
import hashlib
import json
from pathlib import Path
import sys
from practice import build_model, cubes, torch

if __name__=="__main__":
    torch.set_num_threads(1)
    root=Path(sys.argv[1]);out=[]
    for seed in (9731,9743,9769):
        folder=root/f"C-balanced-trace_pair-{seed}"
        path=folder/"weights.pt"
        expected=json.loads((folder/"metrics.json").read_text())["trained_weights_sha256"]
        assert hashlib.sha256(path.read_bytes()).hexdigest()==expected
        model=build_model("C",seed)
        model.load_state_dict(torch.load(path,weights_only=True))
        model.eval();out.append(dict(seed=seed,sha256=expected,cubes=cubes(model)))
    Path(sys.argv[2]).write_text(json.dumps(out,separators=(",",":")))
