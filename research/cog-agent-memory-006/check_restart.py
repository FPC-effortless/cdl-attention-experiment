"""Three CPU optimizer updates total; exact checkpoint plumbing, not a fit."""
from pathlib import Path
import copy
import json
import shutil
import tempfile
import torch
import numpy as np

from train import TrainConfig, train
import train as training


def same(a, b):
    if torch.is_tensor(a):
        return torch.is_tensor(b) and torch.equal(a, b)
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and np.array_equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys()==b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return type(a)==type(b) and len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a == b


def main():
    torch.set_num_threads(2)
    root = Path(__file__).resolve().parent
    cfg = TrainConfig('cog', seed=6006001, decisions=4096, batch_size=2,
                      tbptt=16, train_delays=(0,), engineering=True)
    with tempfile.TemporaryDirectory(prefix='cog006_resume_') as temporary:
        temporary=Path(temporary)
        continuous, restored = (temporary/name for name in ('continuous','restored'))
        saved = temporary/'after_first_update.pt'
        original_save = training.atomic_save
        def capture_first(payload,path):
            original_save(payload,path)
            if payload['counters']['updates']==1 and not saved.exists():
                shutil.copyfile(path,saved)
        training.atomic_save = capture_first
        try:
            # Two genuinely uninterrupted updates; intercept the first boundary.
            train(cfg,continuous,'cpu',max_updates=2,checkpoint_every=1)
        finally:
            training.atomic_save = original_save
        assert saved.exists()
        train(cfg,restored,'cpu',resume=saved,max_updates=2)
        a=torch.load(continuous/'latest.pt',map_location='cpu',weights_only=False)
        b=torch.load(restored/'latest.pt',map_location='cpu',weights_only=False)
        checks={name:same(a[name],b[name]) for name in ('model','optimizer','rng','carried_state','cursor')}
        ca,cb=copy.deepcopy(a['counters']),copy.deepcopy(b['counters'])
        ca.pop('seconds');cb.pop('seconds')
        checks['counters_except_walltime']=same(ca,cb)
        assert all(checks.values()), checks
        assert a['cursor']['offset']==32 and a['carried_state'] is not None
        result=dict(engineering_only=True,scientific_fits=0,total_executed_optimizer_updates=3,
            comparison='two uninterrupted updates versus resume after first update and one additional update',
            total_cpu_optimizer_updates_this_turn=6,prior_superseded_duplicate_resume_updates=3,
            tested_arm='cog',batch_size=2,tbptt=16,checkpoint_within_episode=True,
            torch=torch.__version__,numpy=np.__version__,checks=checks,
            identity_sha256=a['identity_sha256'],deterministic_regeneration_checked=True)
        path=root/'engineering_restart_check.json'
        if path.exists():
            shutil.copyfile(path,root/'engineering_restart_check_superseded_duplicate_resume.json')
        path.write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result),flush=True)


if __name__=='__main__':
    main()
