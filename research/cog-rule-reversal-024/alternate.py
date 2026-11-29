"""Repeat the entire second-stage comparison at the opposite instruction placement."""
from repair024 import *
if __name__=='__main__':
    torch.set_num_threads(1)
    while not (ROOT/'action-scores.json').exists():time.sleep(2)
    kind,pos,lex=winners()['match']
    jobs=[(seed,kind,'near' if pos=='far' else 'far',lex,obj)
          for obj in ('standard','crossed','margin') for seed in SEEDS]
    with ProcessPoolExecutor(3) as ex:
        list(ex.map(run,jobs))
        list(ex.map(confirm,jobs))
