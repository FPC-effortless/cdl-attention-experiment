from transfer029 import *
if __name__ == '__main__':
    torch.set_num_threads(1)
    while not (ROOT/'all-choice.json').exists():time.sleep(2)
    tag=json.loads((ROOT/'all-choice.json').read_text())['best']
    if tag not in ('000',finalists()):
        with ProcessPoolExecutor(3) as ex:list(ex.map(audit,[(s,tag) for s in SEEDS]))
