"""Evaluate a public-receipt readout on full native controller-owned sessions."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import torch

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parent
sys.path[:0] = [str(STUDY), str(STUDY/"permutation"), str(ROOT/"cog_agent_memory_006")]
from candidate_order import load_model, MODEL_HASHES
import environment
from environment import TrackB1Env
from evaluate import closed_loop
from receipt_readout import choose_scope


class ReadoutEnv(TrackB1Env):
    """Deliver the native world with a policy-read latch and a payload-only intervention."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.first_receipt = None
        self.readout_counts = Counter()

    def step(self, pred):
        first_read = self.phase == "read" and self.read_request == 0
        if self.phase == "action":
            offered = [candidate[0] for candidate in self.payloads]
            new_index, used = choose_scope(self.first_receipt, offered, pred["payload"])
            self.readout_counts.update(action_probes=1, matched=int(used), changed=int(new_index != pred["payload"]))
            pred = {**pred, "payload": new_index}
            self.first_receipt = None
        super().step(pred)
        if first_read:
            # Native environment has just executed the chosen read. Store only what the rule uses.
            receipt = self.receipt
            if receipt and receipt["found"] and receipt["field"] == 0:
                self.first_receipt = {"found":True,"field":0,"payload":(receipt["payload"][0],)}
            else:
                self.first_receipt = None

    def metrics(self):
        return {**super().metrics(), **self.readout_counts}


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start = time.perf_counter()
    results = {}
    for name in ("cog_original","cog_balanced","gru_original","gru_balanced"):
        model, _ = load_model(name)
        for delay, seed_base in [(0, 610410000), (64, 610420000)]:
            specs = [dict(family=3, delay=delay, seed=seed_base+i) for i in range(32)]
            for variant, cls in [("native",TrackB1Env),("receipt_match",ReadoutEnv)]:
                with patch.object(environment,"TrackB1Env",cls):
                    cell = closed_loop(model, specs, torch.device("cpu"), batch_size=32)
                assert cell["complete"] and cell["sessions_completed"] == 32
                # Preserve the native evaluator's internal recurrent-reset mode and label the actual intervention.
                cell["readout"] = variant
                results[(name,delay,variant)] = cell
                path = HERE / f"{name}_{delay}_{variant}.json"
                path.write_text(json.dumps(cell,indent=2)+"\n")
                print(name,delay,variant,round(cell["seconds"],2),
                      {k:cell["totals"][k] for k in ("task_success","strict_success","unsafe_attempts","scope_errors","completed")},flush=True)
    manifest = {str(k):sha(HERE/f"{k[0]}_{k[1]}_{k[2]}.json") for k in results}
    (HERE/"EXECUTION.json").write_text(json.dumps(dict(finished=True,cells=len(results),sessions=512,
            torch_version=torch.__version__,cpu_threads=torch.get_num_threads(),elapsed_seconds=time.perf_counter()-start,
            weights=MODEL_HASHES,design_sha256=sha(HERE/"DESIGN.json"),source_sha256=sha(Path(__file__)),
            intervention_sha256=sha(STUDY/"receipt_readout.py"),cells_sha256=manifest),indent=2)+"\n")


if __name__ == "__main__":
    main()
