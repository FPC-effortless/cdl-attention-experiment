"""Validate remotely restored TRI optimizer checkpoints before restarting a run."""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import zipfile

import numpy as np
import torch
import torch.nn.functional as F

PARENT = "954590745aae2ed3f0305af002850b24b2f384256aa9c0d1ec09b4b2f686ce24"
DEV = "7d5377e9aac6670c5cad00a3c5bfb0c76befdd36ae97c001e8a99442bf02337b"
OFFSETS = "35ac552ef7ebb26f7ef9561f3d325b1edb3e31d0687c23ee7be9fe99a8067112"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verified_example(corpus):
    with zipfile.ZipFile(corpus) as archive:
        raw = archive.read("dev.bin")
        offsets_raw = archive.read("dev_offsets.npy")
    require(hashlib.sha256(raw).hexdigest() == DEV, "wrong development bytes")
    require(hashlib.sha256(offsets_raw).hexdigest() == OFFSETS, "wrong offsets")
    offsets = np.load(io.BytesIO(offsets_raw), allow_pickle=False)
    start = next(int(i) for i, j in zip(offsets, offsets[1:]) if j-i >= 129)
    return torch.tensor([list(raw[start:start + 129])]), start


def step_set(state):
    return {int(item["step"].item()) for item in state.values()}


def replay(args):
    require(file_hash(Path(__file__).with_name("tri_parent.py")) == PARENT,
            "wrong TRI source")
    import tri_parent
    require(args.cog.resolve() != args.attention.resolve(), "not two restored files")
    expected = {"cog": args.cog_sha256, "attention": args.attention_sha256}
    paths = {"cog": args.cog, "attention": args.attention}
    # Fail closed for the entire pair before loading either model.
    for arm, path in paths.items():
        require(path.is_file() and file_hash(path) == expected[arm],
                f"{arm}: checkpoint missing or SHA-256 mismatch")
    batch, offset = verified_example(args.corpus)
    summary = {}
    for arm, path in paths.items():
        c = torch.load(path, weights_only=True, map_location="cpu")
        require(c["arm"] == arm and c["step"] == args.step, f"{arm}: wrong lineage")
        if args.draw_hash:
            require(c["proto"]["draw_hash"] == args.draw_hash, f"{arm}: wrong data draw")
        m = tri_parent.build("17m", ("H" if arm == "cog" else "A") * 12, 9301)
        m.load_state_dict(c["model"], strict=True)
        optimizer = torch.optim.AdamW(m.parameters(), fused=False)
        optimizer.load_state_dict(c["optimizer"])
        for group in optimizer.param_groups:
            group.update(fused=False, foreach=False, capturable=False)
        nonempty = optimizer.state
        absent = {name for name, param in m.named_parameters() if param not in nonempty}
        expected_unused = ({f"local.{head}.{field}" for head in ("keyhead", "valhead")
                            for field in ("weight", "bias")} if arm == "attention" else set())
        require(absent == expected_unused, f"{arm}: unexpected optimizer slot coverage")
        require(step_set(nonempty) == {args.optimizer_step}, f"{arm}: wrong optimizer step")
        del c
        m.train()
        z = m(batch[:, :-1])
        loss = F.cross_entropy(z.flatten(0, 1), batch[:, 1:].reshape(-1))
        require(math.isfinite(float(loss.detach())), f"{arm}: nonfinite loss")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
        require({param for param in m.parameters() if param.grad is not None} == set(nonempty),
                f"{arm}: gradient path and restored optimizer slots differ")
        optimizer.step()
        require(step_set(nonempty) == {args.optimizer_step + 1},
                f"{arm}: not all optimizer slots advanced")
        require(all(bool(torch.isfinite(p).all()) for p in m.parameters()),
                f"{arm}: nonfinite updated parameters")
        summary[arm] = dict(bytes=path.stat().st_size, sha256=expected[arm],
                            checkpoint_step=args.step, optimizer_slots=len(nonempty), unused_parameters=sorted(absent),
                            optimizer_step_before=args.optimizer_step,
                            optimizer_step_after=args.optimizer_step + 1,
                            resume_smoke_bpb=float(loss.detach()) / math.log(2),
                            gradient_norm_before_clipping=float(grad_norm))
        del m, optimizer, nonempty, z, loss
    return dict(result="both_restored_and_advanced_in_memory", models=summary,
                torch=str(torch.__version__), device="cpu",
                example="one WikiText-103 development document, software check only",
                example_byte_offset=offset, byte_targets=128, output_weights_written=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cog", "attention", "corpus"):
        p.add_argument(f"--{name}", type=Path, required=True)
    for name in ("cog-sha256", "attention-sha256"):
        p.add_argument(f"--{name}", required=True)
    for name in ("step", "optimizer-step"):
        p.add_argument(f"--{name}", type=int, required=True)
    p.add_argument("--draw-hash")
    torch.set_num_threads(2)
    print(json.dumps(replay(p.parse_args()), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
