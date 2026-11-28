"""Matched adaptation on the two archived depth-comparison parents."""
import hashlib,io,json,os,zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import torch
import search as s
def one(size):
    with zipfile.ZipFile(Path(os.environ["COG_DEPTH"])/f"{size}-C-9769.zip") as z:
        weights=z.read("matched_data_weights.pt");metadata=json.loads(z.read("metrics.json"))
    m=s.build_model("C",9769,size);m.load_state_dict(torch.load(io.BytesIO(weights),weights_only=True))
    c=json.loads((s.HERE/"selection.json").read_text())["chosen"]
    before=s.eval_model(m,9769,1,True);s.train_model(m,9769,c,96)
    return dict(parameters=sum(p.numel() for p in m.parameters()),parent_sha=hashlib.sha256(weights).hexdigest(),
                manifest=metadata["corpus"]["manifest_sha256"],before=before,after=s.eval_model(m,9769,1,True))
if __name__=="__main__":
    torch.set_num_threads(1);s.CORP=s.load_corpus(os.environ.get("COG_CORPUS","trace_corpus"))
    sizes=("1m","10m")
    with ProcessPoolExecutor(2) as ex:r=dict(zip(sizes,ex.map(one,sizes)))
    (s.HERE/"depth.json").write_text(json.dumps(r))
