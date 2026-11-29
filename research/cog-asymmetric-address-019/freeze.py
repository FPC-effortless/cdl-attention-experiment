"""Complete the 128-update factorial with early decoder freezing."""
from search19 import *
import search19
if __name__=="__main__":
    torch.set_num_threads(1)
    search19.CORP=s.old.load_corpus('trace_corpus')
    coef=json.loads((ROOT/'selection.json').read_text())['selected'][-1][0]
    with ProcessPoolExecutor(6) as ex:list(ex.map(fit,[(seed,c,1,128) for c in (0,coef) for seed in s.SEEDS]))
