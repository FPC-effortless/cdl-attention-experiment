from boundary033 import *
import test033 as e
def go(job):
    e.load=load_bound;e.run(job)
if __name__=='__main__':
    import time
    while not (ROOT/'bchoice.json').exists():time.sleep(1)
    _,ctx,_,t=json.loads((ROOT/'bchoice.json').read_text())['best'].split('_')
    tag=f'bound_{ctx}_2_{t}'
    with ProcessPoolExecutor(3) as ex:list(ex.map(go,[(s,tag) for s in SEEDS]))
