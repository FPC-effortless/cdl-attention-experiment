"""Compare evidence from four of eight inputs with known complete model tables."""
import itertools
import json
from pathlib import Path
import sys
from collections import Counter
from support import support

def measure(cubes):
    counts=Counter()
    for cube in cubes:
        p=cube["pred"];s=support(p)
        counts["cubes"]+=1;counts["all_relevant"]+=s==7
        counts["constant"]+=s==0;counts["exact"]+=p==cube["truth"]
        for observed in itertools.combinations(range(8),4):
            for bit in (1,2,4):
                e=[p[i]!=p[i^bit] for i in observed if i<(i^bit) and i^bit in observed]
                counts["partial_variable_tables"]+=1
                counts["certified_positive"]+=any(e)
                counts["silent_but_relevant"]+=bool(s&bit) and not any(e)
                counts["unchanged_edge_but_relevant"]+=bool(s&bit) and False in e
                counts["unchanged_edge_and_no_witness_but_relevant"]+=bool(s&bit) and False in e and not any(e)
    return counts
if __name__=="__main__":
    root=Path(sys.argv[1])
    records={f"frozen-{r['seed']}":measure(r["cubes"]) for r in json.loads((root/"frozen.json").read_text())}
    for p in sorted((root/"results").glob("*.json")):
        records[p.stem]=measure(json.loads(p.read_text())["cubes"])
    (root/"partial_summary.json").write_text(json.dumps(records,indent=2))
