from decay026 import *
import time
if __name__=='__main__':
    torch.set_num_threads(1)
    while not (ROOT/'selection.json').exists():time.sleep(2)
    best=json.loads((ROOT/'selection.json').read_text())['best']
    with ProcessPoolExecutor(3) as ex:
        list(ex.map(trace,itertools.product(SEEDS,('known','novel'),sorted(set((best,'000'))))))
