"""Full-budget margin-loss control and trained prefix/adaptive-reference comparisons."""
import run029 as core
from frozen029 import *
import time
BASE_SETUP=core.setup
def advanced(seed,tag):
    m=BASE_SETUP(seed,1);l=m.parent.core.blocks[0];l.__class__=AlternativeLayer
    l.prefix_weight=2. if tag in ('prefix','combined') else 1.
    l.adaptive=tag in ('adaptive','combined')
    return m
def train(job):
    seed,tag=job
    if tag=='110':return core.fit((seed,tag,256))
    # Same training implementation, same episode sequence, separate filenames.
    directory=ROOT/tag;directory.mkdir(exist_ok=True)
    old=core.ROOT
    try:
        core.ROOT=directory;core.setup=lambda s,sharp:advanced(s,tag)
        core.fit((seed,'111',256))
    finally:core.setup=BASE_SETUP;core.ROOT=old
def check(job):
    seed,tag=job
    if tag=='110':return core.test((seed,tag))
    m=advanced(seed,tag);m.load_state_dict(torch.load(ROOT/tag/f'{seed}-111-256.pt',weights_only=True))
    out=score(m,cases()[0][12:],29417,list(itertools.product((4,7,9),('first','middle','last','wide'))))
    (ROOT/f'test-{seed}-{tag}.json').write_text(json.dumps(out,separators=(',',':')))
if __name__=='__main__':
    torch.set_num_threads(1)
    jobs=list(itertools.product(SEEDS,('110','prefix','adaptive','combined')))
    with ProcessPoolExecutor(3) as ex:
        list(ex.map(train,jobs));list(ex.map(check,jobs))
