"""Compare a 64-event prefill with 64 serialized transitions on fixed learned controllers."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from diagnostic import load_model, initialize, gap_stream, score_queries, digest


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cells = []
    with torch.inference_mode():
        for name in ("cog_original", "gru_original"):
            model = load_model(name)
            for template in (1, 11):
                worlds, s0 = initialize(model, [template])
                x = gap_stream(template, 64)
                batch = torch.from_numpy(np.repeat(x[None], 4, axis=0))
                _, chunk_state = model(batch, s0)
                serial_state = s0
                for step in range(64):
                    _, serial_state = model(batch[:, step:step+1], serial_state)
                rows = [score_queries((name, model), worlds, state, 64, {template: digest(x)})
                        for state in (chunk_state, serial_state)]
                peak_error = 0
                for a, b in zip(*rows):
                    for key in ("action_index", "payload_index", "joint_success", "scope_correct", "read_trace"):
                        assert a[key] == b[key]
                    for key in ("action_logits", "payload_logits"):
                        error = np.max(np.abs(np.asarray(a[key]) - np.asarray(b[key])))
                        peak_error = max(peak_error, float(error))
                assert peak_error <= 2e-4
                cells.append(dict(model=name, template=template, decisions=8,
                                  max_abs_logit_error=peak_error))
    result = dict(passed=True, device="cpu", torch=torch.__version__,
                  serialized_steps=64, cells=cells,
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (HERE / "STREAM_CHECK.json").write_text(json.dumps(result, indent=2)+"\n")
    print(result)


if __name__ == "__main__":
    main()
