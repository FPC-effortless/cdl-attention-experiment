"""Compare the main COG baseline with the already archived four-digit run."""
import json
import sys
from pathlib import Path

def verify(current,previous):
    for seed in (9731,9743,9769,9791):
        a=json.loads((current/f"C-{seed}-0.json").read_text())
        b=json.loads((previous/f"C-{seed}-grouped.json").read_text())
        assert a["replay_sha"]==b["replay_sha"]
        assert a["bpb"]==b["bpb"]
        assert a["held"]=={d:b[d] for d in ("symbol","english")}
        assert a["transfer"]==b["transfer"]
    print("All four COG baseline held, transfer and language outputs exactly reproduce the preceding experiment.")

if __name__=="__main__":
    verify(Path(sys.argv[1]),Path(sys.argv[2]))
