"""Corpus-only source-role contrast. No diagnostic prediction enters the language model."""
from collections import Counter,defaultdict
import json,re,os,itertools
from pathlib import Path
import numpy as np
TRAIN=(("File","Tale"),("Fact","Myth"),("Seal","Hoax"),("Deed","Fibs"),("Real","Lies"),("Good","Harm"),("Deem","Joke"),("Oath","Scam"),("Sure","Deny"),("Firm","Gibe"))
TEST=(("True","Fake"),("Valid","False"),("Sound","Bogus"),("Proven","Untrue"),("Genuine","Suspect"),("Honest","Forged"),("Vetted","Fabled"))
def run(root):
    pairs=[tuple(w.lower() for w in pair) for pair in TRAIN+TEST]
    words=sorted({w for pair in pairs for w in pair});base=Counter();rows=defaultdict(Counter)
    offsets=np.load(root/"train_offsets.npy");counts=Counter()
    with (root/"train.bin").open("rb") as f:
        for length in np.diff(offsets):
            seq=re.findall(rb"[a-z]+",f.read(int(length)).lower())
            base.update(seq)
            needles=set(seq)&target
            if not needles:continue
            for j,t in enumerate(seq):
                if t in needles:
                    counts[t]+=1;rows[t].update(seq[max(0,j-4):j]+seq[j+1:j+5])
    vocab=[v for v,_ in base.most_common(12000)];freq=np.array([base[v] for v in vocab],float);freq/=sum(base.values())
    vectors={}
    for w in words:
        row=rows[w.encode()];z=np.array([row[v] for v in vocab],float)
        v=np.maximum(0,np.log((z+1)/(sum(row.values())*freq+1)))*np.sqrt(z/(z+5))
        vectors[w]=v/max(np.linalg.norm(v),1e-12)
    contrasts=np.array([vectors[a]-vectors[b] for a,b in pairs]);tr=contrasts[:len(TRAIN)];test=contrasts[len(TRAIN):]
    scores=test@tr.mean(0);similarity=test@tr.T
    null=np.array([(similarity@signs>0).sum() for signs in itertools.product((-1,1),repeat=len(TRAIN))])
    direction=tr.mean(0)
    threshold=float(np.mean([vectors[w]@direction for pair in pairs[:len(TRAIN)] for w in pair]))
    single=[(float(vectors[a]@direction-threshold),float(vectors[b]@direction-threshold)) for a,b in pairs[len(TRAIN):]]
    return dict(training_midpoint=threshold,centered_word_scores=single,both_words_classified=sum(a>0>b for a,b in single),occurrences={w:counts[w.encode()] for w in words},pairs=TEST,margin=scores.tolist(),
                correct=int((scores>0).sum()),label_flip_tail=float(np.mean(null>=(scores>0).sum())))
if __name__=="__main__":
    target={w.lower().encode() for pair in TRAIN+TEST for w in pair}
    out=run(Path(os.environ.get("COG_CORPUS","trace_corpus")))
    Path(__file__).with_name("lexical.json").write_text(json.dumps(out,indent=2))
