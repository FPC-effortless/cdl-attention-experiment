from guard033 import *
from stress033 import run as stress
if __name__=='__main__':
    while not (ROOT/'cal-choice.json').exists():time.sleep(1)
    tag=json.loads((ROOT/'cal-choice.json').read_text())['best']
    with ProcessPoolExecutor(3) as ex:
        if tag!=json.loads((ROOT/'gchoice.json').read_text())['best']:list(ex.map(trial,[(s,tag) for s in SEEDS]))
        list(ex.map(stress,[(s,tag) for s in SEEDS]))
