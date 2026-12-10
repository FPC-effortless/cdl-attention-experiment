"""Local orchestration only. Two independent processes; no remote allocation."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess,sys

def run(job):
    arm,seed=job
    path=Path(f'run-{arm}-{seed}.log')
    with path.open('w') as f:
        result=subprocess.run([sys.executable,'research/cog-targeted-rescue-001/run.py','--inputs','inputs','--out','results','--arm',arm,'--seed',str(seed),'--n','4'],stdout=f,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError(f'{arm}-{seed}: see {path}')
    print(arm,seed,'completed',flush=True)

if __name__=='__main__':
    jobs=[(a,s) for s in (9011,9029) for a in ('U','U_ctx','A0')]
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(run,jobs))
