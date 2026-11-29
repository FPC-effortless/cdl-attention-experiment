from boundary033 import *
import test033 as evaluation, time
def test(job):
    seed,tag=job
    if tag.startswith('bound_'):evaluation.load=load_bound
    evaluation.run(job)
if __name__=='__main__':
    while not ((ROOT/'worlds.json').exists() and (ROOT/'choice.json').exists()):time.sleep(1)
    tag=json.loads((ROOT/'choice.json').read_text())['best']
    # Matched objective and architecture, different replay weights.
    with ProcessPoolExecutor(3) as ex:
        for weight in ('1','4'):
            arm=tag.rsplit('-',1)[0]+'-'+weight
            if arm!=tag:list(ex.map(test,[(s,arm) for s in SEEDS]))
        while not (ROOT/'bchoice.json').exists():time.sleep(1)
        tag=json.loads((ROOT/'bchoice.json').read_text())['best'];list(ex.map(test,[(s,tag) for s in SEEDS]))
