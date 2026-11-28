"""Independent finite enumeration and exact attribution on a binary lookup cube."""
from collections import Counter
from itertools import product
import json


def support(table):
    return sum(bit for bit in (1,2,4) if any(table[x]!=table[x^bit] for x in range(8)))

def enumerate_tables():
    truth=list(product((0,1),repeat=8));actual=[support(t) for t in truth]
    counts=Counter();by_size=Counter()
    for p in product((-1,0,1),repeat=8):
        observed=[i for i in range(8) if p[i]>=0]
        feasible={s for t,s in zip(truth,actual) if all(t[i]==p[i] for i in observed)}
        minimal=[s for s in feasible if not any(q!=s and (s&q)==q for q in feasible)]
        must=7
        for s in feasible:must &= s
        if len(feasible)==1:
            counts["identified"]+=1;by_size[len(observed)]+=1
        else: counts["ambiguous"]+=1
        counts["multiple_minimal"]+=len(minimal)>1
        counts["disjunctive_only"]+=len({p[i] for i in observed})>1 and must==0
        for bit in (1,2,4):
            witnesses=[p[i]!=p[i^bit] for i in observed if i^bit in observed and i<(i^bit)]
            assert any(witnesses)==bool(must&bit)
            possible=any(s&bit for s in feasible)
            assert possible==(any(witnesses) or len(observed)<8)
            if False in witnesses and possible:
                counts["unchanged_relevant" if must&bit else "unchanged_unresolved"]+=1
        # Projection collisions are exactly the obstructions to a sufficient subset.
        for mask in range(8):
            covers=all(p[i]==p[j] or (i^j)&mask for i in observed for j in observed)
            assert bool(covers)==any((mask&s)==s for s in feasible)
    return dict(counts=counts,identified_by_size=by_size,completion_comparisons=3**8*2**8)

if __name__=="__main__":
    print(json.dumps(enumerate_tables(),indent=2))
