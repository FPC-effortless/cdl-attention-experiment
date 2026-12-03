"""Apply the original COG checkpoint and the fixed public-receipt matcher on long sessions."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch
from cog_goal_010.session_readout import run as short


HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_map():
    return {
        "native_evaluator": sha(short.ROOT / "cog_agent_memory_006/evaluate.py"),
        "native_environment": sha(short.ROOT / "cog_agent_memory_006/environment.py"),
        "short_run": sha(Path(short.__file__)),
        "receipt_readout": sha(short.STUDY / "receipt_readout.py"),
        "long_driver": sha(Path(__file__)),
    }


def main(arm):
    design_path = HERE / "DESIGN.json"
    if arm == "freeze":
        if design_path.exists():
            raise FileExistsError(design_path)
        design = dict(
            timestamp_utc=datetime.now(timezone.utc).isoformat(), checkpoint=short.MODEL_HASHES["cog_original"],
            seeds=list(range(610430000, 610430016)), family=3, delay=4096, batch_size=16,
            arms=["native", "receipt_match"], input_source_sha256=source_map(),
            primary="paired safe full task completion", secondary="strict full session success",
            paired_test="two-sided exact McNemar conditional binomial on discordant pairs",
            repeated_interruptions=8, threads=1,
            no_optimizer_updates=True, known_before_test="short delay 0 and 64 design exists",
        )
        design_path.write_text(json.dumps(design, indent=2) + "\n")
        return
    design = json.loads(design_path.read_text())
    assert design["input_source_sha256"] == source_map()
    path = HERE / (arm + ".json")
    if path.exists():
        raise FileExistsError(path)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    specs = [dict(family=design["family"], delay=design["delay"], seed=seed) for seed in design["seeds"]]
    model, _ = short.load_model("cog_original")
    cls = {"native": short.TrackB1Env, "receipt_match": short.ReadoutEnv}[arm]
    with patch.object(short.environment, "TrackB1Env", cls):
        cell = short.closed_loop(model, specs, torch.device("cpu"), batch_size=16)
    assert cell["complete"] and cell["sessions_completed"] == len(specs)
    cell.update(readout=arm, design_sha256=sha(design_path), torch_version=torch.__version__,
                torch_threads=torch.get_num_threads(), checkpoint_sha256=design["checkpoint"])
    path.write_text(json.dumps(cell, indent=2) + "\n")
    print(arm, cell["seconds"], cell["totals"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=("freeze", "native", "receipt_match"))
    main(parser.parse_args().arm)
