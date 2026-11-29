"""Matched continuation study. Run from workspace root with the prior torch environment."""
import itertools
import json
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'cog-load-revision-022'))
from disjoint import panel, key, restore, names, worlds, render, s, torch, F, np, SEEDS

BASE = ('File', 'Tale')
TRAIN = (BASE, ('Fact', 'Myth'), ('Record', 'Rumour'), ('Report', 'Fiction'))
PANEL = {
    'original': BASE, 'trained_alternate': TRAIN[1], 'prior_unseen': ('Proof', 'Fable'),
    'new_pair': ('Truth', 'Story'), 'nonce': ('Zobek', 'Wimul'),
    'padded_original': (' File', ' Tale'),
}

def examples(w, roster, pair):
    return [(t.replace(role + ':', label + ':'), y)
            for role, label in zip(BASE, pair)
            for t, y in render(w, roster, 'facts', role)]

def forward_rows(m,rows):
    lengths = [len(t) for t,_ in rows]
    if min(lengths)==max(lengths):
        return s.old.forward(m,rows)
    indices = sorted(range(len(rows)),key=lengths.__getitem__)
    outputs, labels = [], []
    for _,items in itertools.groupby(indices,key=lengths.__getitem__):
        z,y = s.old.forward(m,[rows[i] for i in items])
        outputs.append(z)
        labels.append(y)
    restore_order = torch.argsort(torch.tensor(indices))
    return torch.cat(outputs)[restore_order],torch.cat(labels)[restore_order]

def fit(job):
    seed, diverse, fresh, focus = job
    if (HERE / ('-'.join(map(str,job))+'.json')).exists():return
    m = restore(seed, 'owner', 'ctx-{}-owner-2')
    ws, rosters = panel()
    held = {key(w) for w in ws}
    used_names = set(itertools.chain.from_iterable(rosters))
    rng = np.random.default_rng(seed + 23000)
    opt = torch.optim.AdamW(m.parameters(), lr=.00015, betas=(.9,.95))
    m.train()
    for _ in range(96):
        w = worlds(1,rng)[0]
        while key(w) in held:
            w = worlds(1,rng)[0]
        ns = names(rng)
        while used_names.intersection(ns):
            ns = names(rng)
        u = rng.random()
        idx = int(rng.integers(len(TRAIN)))
        rows = examples(w, ns if u < (.9 if fresh else .6) else s.NAMES, TRAIN[idx] if diverse else BASE)
        z,y = forward_rows(m,rows)
        losses = F.cross_entropy(z,y,reduction='none').reshape(2,4)
        loss = (losses.mean() + losses[:,0].mean()) / 2 if focus else losses.mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1)
        opt.step()
    tag = '-'.join(map(str,job))
    torch.save(m.state_dict(), HERE / (tag + '.pt'))
    score(m,tag,ws[:48],rosters[:48],('original','prior_unseen','new_pair'))

@torch.inference_mode()
def score(m,tag,ws,rosters,conditions):
    m.eval()
    result = {}
    for label in conditions:
        for fresh in (False,True):
            groups = [examples(w,ns if fresh else s.NAMES,PANEL[label]) for w,ns in zip(ws,rosters)]
            flags = []
            for i in range(0,len(groups),12):
                z,y = forward_rows(m,sum(groups[i:i+12],[]))
                flags.extend((z.argmax(1)==y).reshape(-1,8).tolist())
            result[label+'_'+str(int(fresh))] = flags
    (HERE / (tag+'.json')).write_text(json.dumps(result,separators=(',',':')))

def confirm(job):
    seed, arm = job
    m = restore(seed,'owner','ctx-{}-owner-2')
    tag = str(seed)+'-'+arm
    if arm != 'parent':
        m.load_state_dict(torch.load(HERE/(tag+'.pt'),weights_only=True))
    ws,ns = panel()
    score(m,'test-'+tag,ws[48:],ns[48:],PANEL)

if __name__=='__main__':
    torch.set_num_threads(1)
    arms = list(itertools.product((0,1), repeat=3))
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(fit,[(seed,*arm) for arm in arms for seed in SEEDS]))
        def dev(arm):
            flags = [json.loads((HERE/('-'.join(map(str,(seed,*arm)))+'.json')).read_text()) for seed in SEEDS]
            return sum(np.array(d[c+'_1']).all(1).sum() for d in flags for c in ('prior_unseen','new_pair'))
        winner = max(arms,key=dev)
        armname = lambda arm:'-'.join(map(str,arm))
        (HERE/'selection.json').write_text(json.dumps({armname(a):int(dev(a)) for a in arms}))
        list(pool.map(confirm,[(seed,arm) for arm in dict.fromkeys(('parent','0-0-0',armname(winner))) for seed in SEEDS]))
