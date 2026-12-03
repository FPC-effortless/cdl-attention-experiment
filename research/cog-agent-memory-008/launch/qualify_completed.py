"""Record all-four checkpoint qualification before any future-panel execution."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate_repair import qualify

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--paths', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    paths = json.loads(args.paths.read_text())
    checkpoints = {name: torch.load(path, map_location='cpu', weights_only=False)
                   for name, path in paths.items()}
    qualify(checkpoints)
    result = dict(all_four_qualified=True, future_panel_observations_generated=0,
                  checkpoint_sha256={name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
                                     for name, path in paths.items()})
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)
