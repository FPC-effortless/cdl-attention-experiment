from owners import *
import confirm,time,route
def measure(job):
    seed,mode=job;tag=f'preserve-{seed}-{mode}'
    while not (ROOT/(tag+'.json')).exists():time.sleep(2)
    m=start(seed);m.load_state_dict(torch.load(ROOT/(tag+'.pt'),weights_only=True));m.eval()
    (ROOT/f'random-{tag}.json').write_text(json.dumps(confirm.random_test(m)))
    route.run((seed,tag))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as ex:list(ex.map(measure,[(seed,mode) for mode in ('role_value','role','address') for seed in s.SEEDS]))
    def dev(mode):
        return sum(all(row) for seed in s.SEEDS for row in json.loads((ROOT/f'preserve-{seed}-{mode}.json').read_text())['dev'])
    winner=max(('role','role_value','address'),key=dev)
    (ROOT/'preserve-selection.json').write_text(json.dumps(dict(winner=winner,scores={m:dev(m) for m in ('role','role_value','address')})))
    with ProcessPoolExecutor(3) as ex:list(ex.map(confirm.evaluate,[(seed,f'preserve-{seed}-{winner}') for seed in s.SEEDS]))
