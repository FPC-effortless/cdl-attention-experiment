"""Transparent byte predictors fitted to the same library of technical training windows."""
from language025 import *
if __name__=='__main__':
    windows=technical_training()[0].numpy();evalblocks=prose()[0].numpy()
    previous=windows[:,:-1].ravel().astype(int);following=windows[:,1:].ravel().astype(int)
    freq=np.bincount(following,minlength=256)+1
    transition=np.bincount(previous*256+following,minlength=65536).reshape(256,256)+1
    before=evalblocks[:,:-1];after=evalblocks[:,1:]
    out={'training_windows':len(windows),'validation_windows':len(evalblocks),'target_bytes':int(after.size),
         'uniform_byte_bpb':8.,'unigram_bpb':float(-np.log2(freq[after]/freq.sum()).mean()),
         'bigram_bpb':float(-np.log2(transition[before,after]/transition.sum(1)[before]).mean())}
    (ROOT/'byte-baselines.json').write_text(json.dumps(out,indent=2))
    print(out)
