"""Conservative paired summaries; incomplete panels cannot pass promotion."""
import argparse
import json
import math
from pathlib import Path
import statistics

from campaign import ARMS, SEEDS

CONTRASTS = (("walsh", "native"), ("walsh", "band"), ("walsh", "dense_small"),
             ("native_slow", "native"), ("walsh_slow", "walsh"), ("walsh_slow", "band_slow"),
             ("native_cross", "native"), ("native_geo", "native_cross"),
             ("combined_cross", "walsh_slow"), ("combined_geo", "combined_cross"))


def summarize(records):
    keyed = {}
    for result in records:
        key = (result["arm"], result["seed"])
        if key in keyed:
            raise ValueError(f"Duplicate fit {key}")
        if result.get("evidence_kind") != "real_text" or result.get("test_accessed") is not False:
            raise ValueError("Only real-text development receipts belong in this panel")
        if not math.isfinite(result["validation_bpb"]):
            raise ValueError("Nonfinite score")
        keyed[key] = result
    missing = [f"{arm}-{seed}" for arm in ARMS for seed in SEEDS if (arm, seed) not in keyed]
    for seed in SEEDS:
        members = [r for (a, s), r in keyed.items() if s == seed]
        for field in ("targets", "sample_sha256", "sample_plan_sha256", "full_horizon_targets"):
            if len({r[field] for r in members}) > 1:
                raise ValueError(f"Unmatched exposure/sampling: seed {seed}, field {field}")
    contrasts = []
    for candidate, reference in CONTRASTS:
        seeds = [s for s in SEEDS if (candidate, s) in keyed and (reference, s) in keyed]
        differences = [(keyed[candidate, s]["validation_bpb"] / keyed[reference, s]["validation_bpb"] - 1) * 100 for s in seeds]
        complete = len(seeds) == 3 and all(keyed[a, s]["status"] == "complete" for a in (candidate, reference) for s in seeds)
        interval = None
        if len(differences) == 3:
            mean = statistics.mean(differences)
            radius = 4.302652729911275 * statistics.stdev(differences) / math.sqrt(3)
            interval = [mean - radius, mean + radius]
        contrasts.append({"candidate": candidate, "reference": reference, "seeds": seeds,
                          "relative_bpb_difference_percent": differences,
                          "mean_percent": statistics.mean(differences) if differences else None,
                          "paired_t_95_percent_interval": interval,
                          "full_horizon_complete": complete,
                          "one_percent_noninferiority": complete and interval is not None and interval[1] < 1.0})
    return {"missing": missing, "fit_count": len(keyed), "all_full_horizon": not missing and all(r["status"] == "complete" for r in keyed.values()),
            "intelligence_retention_established": False, "contrasts": contrasts,
            "limitations": "Three training seeds; exploratory multiple contrasts. BPB alone cannot establish task competence; no training/inference compute matching is implied."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    records = [json.loads(p.read_text()) for p in args.root.glob("*/final.json")]
    args.out.write_text(json.dumps(summarize(records), indent=2))
