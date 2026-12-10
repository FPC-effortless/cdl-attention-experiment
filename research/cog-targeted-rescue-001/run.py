"""Checkpoint-backed, privileged-diagnostic interventions. Never a training recipe."""
import argparse, collections, hashlib, json, platform, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'math-repair-009-downstream'))
import downstream as ds

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def load_terminal(root, arm, seed):
    folder = root / f'downstream-stage3-{arm}-{seed}'
    receipt = json.loads((folder / 'model_receipt.json').read_text())
    assert receipt['step'] == 1024
    assert receipt['sha256'] == digest(folder / 'model.safetensors')
    assert receipt['lock']['arm'] == arm and receipt['lock']['seed'] == seed
    assert digest(root / 'corpus' / 'manifest.json') == receipt['lock']['corpus']
    for rel, expected in receipt['lock']['source'].items():
        p = HERE.parent / rel
        assert digest(p) == expected, (rel, digest(p), expected)
    # Terminal weights overwrite all initialized parameters, with strict key/shape checks.
    # No artificial pretrained-parent receipt is constructed.
    m = ds.Router.__new__(ds.Router)
    nn.Module.__init__(m)
    m.arm, m.kind = arm, arm.split('_')[0]
    m.base = ds.NativeLM(m.kind)
    m.context = arm.endswith('_ctx')
    m.parent_sha = receipt['lock']['parent_sha']
    if m.context:
        m.ctx = nn.Linear(128, 128)
        m.ctxout = nn.Linear(192, 20)
        m.register_buffer('retention', torch.logit(torch.tensor([.5, .95, .99, .9999]).repeat_interleave(16)))
    m.load_state_dict(load_file(str(folder / 'model.safetensors')), strict=True)
    m.eval()
    assert ds.count(m) == receipt['parameters']
    ev = root / f'downstream-eval-{arm}-{seed}' / 'qualification.json'
    if not ev.exists():
        ev = root / f'eval-{arm}-{seed}' / 'qualification.json'
    old = json.loads(ev.read_text())
    assert old['checkpoint'] == receipt
    return m, old, receipt

class RoutingIntervention:
    def __init__(self, model):
        self.model = model
        self.labels = None
        self.fields = ()
        self.trace = []
        self.handles = []
        for i, (kind, layer) in enumerate(zip(model.base.kinds, model.base.core.blocks)):
            if kind == 'H':
                self.handles.append(layer.register_forward_pre_hook(self.hook(i)))

    def hook(self, layer_index):
        def apply(layer, args):
            h, ax, payload_map, state, side = args
            if layer_index == 0 and self.labels is not None:
                mask = self.labels[..., 0] != ds.IGNORE
                # Only explicit semantic write/read annotations; no background labels.
                mask &= self.labels[..., 0] > 0
                if mask.any():
                    pred = torch.stack([v.argmax(-1) for v in ax], -1)
                    for target, actual in zip(self.labels[mask].tolist(), pred[mask].tolist()):
                        self.trace.append({'target': target, 'pred': actual})
            if not self.fields or self.labels is None:
                return None
            out = list(ax)
            for field in self.fields:
                target = self.labels[..., field]
                mask = (self.labels[..., 0] > 0) & (target != ds.IGNORE)
                forced = torch.full_like(ax[field], -30.)
                forced.scatter_(-1, target.clamp_min(0).unsqueeze(-1), 30.)
                out[field] = torch.where(mask.unsqueeze(-1), forced, ax[field])
            return h, tuple(out), payload_map, state, side
        return apply

    def run(self, x, state=None, labels=None, fields=()):
        self.trace = []
        for start in range(0, x.shape[1], 128):
            self.labels = None if labels is None else labels[:, start:start+128]
            self.fields = fields
            z, state, _, route = self.model(x[:, start:start+128], state)
        self.labels, self.fields = None, ()
        return z, state, route, list(self.trace)

    def close(self):
        for h in self.handles:
            h.remove()

def clone(state):
    return ds.tree(state, lambda t: t.clone())

def swap_component(m, state, component, keys):
    ns, ctx = clone(state)
    layers = list(ns[0])
    if component == 'context':
        return ns, None if ctx is None else ctx.flip(0).contiguous()
    if component == 'side':
        return (layers, ns[1], ds.tree(ns[2], lambda t: t.flip(0).contiguous())), ctx
    for i, kind in enumerate(m.base.kinds):
        if kind != 'H':
            if component == 'kv':
                layers[i] = ds.tree(layers[i], lambda t: t.flip(0).contiguous())
            continue
        fast, mem = layers[i]
        if component == 'fast':
            fast = fast.flip(0).contiguous()
        elif component == 'background':
            mem[:, 8:] = mem.flip(0)[:, 8:]
        elif component in ('target_rows', 'other_rows'):
            relevant = sorted(set(keys))
            rows = relevant if component == 'target_rows' else [k for k in range(8) if k not in relevant]
            mem[:, rows] = mem.flip(0)[:, rows]
        layers[i] = fast, mem
    return (layers, *ns[1:]), ctx

def scored(z, y):
    pred = z.argmax(-1)
    logp = z.log_softmax(-1)
    margin = logp.gather(1, y[:, None]).squeeze(1) - logp.gather(1, y.flip(0)[:, None]).squeeze(1)
    return {'pred': pred.tolist(), 'correct': int((pred == y).sum()),
            'both': bool((pred == y).all()), 'donor_correct': int((pred == y.flip(0)).sum()),
            'donor_both': bool((pred == y.flip(0)).all()), 'target_log_margin': margin.tolist()}

def codebook_probe(m, st, x, labs, keys):
    if m.kind == 'A0':
        return []
    out = []
    for layer_i, layer_state in enumerate(st[0][0]):
        proto = m.base.payload_map[layer_i](torch.eye(8)).tanh()
        for side, key in enumerate(keys):
            indices = ((labs[side, :, 0] == 1) & (labs[side, :, 1] == key)).nonzero().flatten()
            if not len(indices):
                continue
            target = int(labs[side, indices[-1], 2])
            row = layer_state[1][side, key]
            dist = ((proto - row[None]) ** 2).sum(-1)
            out.append({'layer': layer_i, 'side': side, 'key': key, 'target': target,
                        'nearest': int(dist.argmin()), 'norm': float(row.norm()),
                        'target_distance': float(dist[target])})
    return out

def run_model(args, arm, seed):
    start = time.monotonic(); cpu = time.process_time()
    m, old, receipt = load_terminal(args.inputs, arm, seed)
    corpus = ds.Corpus(args.inputs / 'corpus', 'dev')
    route = RoutingIntervention(m)
    rows, collisions = [], []
    preflight = None
    for panel in old['panels']:
        for original in panel['rows'][:args.n]:
            x, y, lab, q = ds.pair(original['seed'], corpus, panel['length'], panel['task'], panel['held'])
            assert [hashlib.sha256(bytes(t.tolist())).hexdigest() for t in x] == original['sha']
            assert y.tolist() == original['target']
            keys = lab[:, -1, 1].tolist()
            assert keys == original['target_key']
            query, qlab = x[:, -q:], lab[:, -q:].clone()
            qlab[:] = ds.IGNORE
            qlab[:, -1, 0] = 2; qlab[:, -1, 1] = lab[:, -1, 1]
            zpre, st, _, traces = route.run(x[:, :-q], labels=lab[:, :-q])
            z, _, _, qtraces = route.run(query, st, labels=qlab)
            if preflight is None:
                z0, s0, _ = ds.prefix(m, x[:, :-q])
                z1, _, _ = ds.prefix(m, query, s0)
                err = float((z - z1).abs().max())
                assert err < 1e-5
                # No-op hook leaves exact execution untouched.
                preflight = {'no_op_max_logit_error': err}
            record = {'arm': arm, 'seed': seed, 'episode': original['seed'],
                      'task': panel['task'], 'length': panel['length'], 'held': panel['held'],
                      'target': y.tolist(), 'input_sha': original['sha'], 'target_key': keys,
                      'historical_pred': original['pred'], 'baseline': scored(z, y),
                      'route_trace': traces + qtraces,
                      'codebook': codebook_probe(m, st, x, lab, keys), 'interventions': {}}
            for side in range(2):
                for pos in ((lab[side,:,0] == 1) | (lab[side,:,0] == 2)).nonzero().flatten().tolist():
                    collisions.append({'kind': int(lab[side,pos,0]), 'suffix_hex': bytes(x[side,max(0,pos-4):pos+1].tolist()).hex(), 'key': int(lab[side,pos,1]), 'task': panel['task']})
            components = ['whole', 'protected_removed', 'kv'] if arm == 'A0' else ['whole', 'protected_removed', 'target_rows', 'other_rows', 'background', 'fast', 'side'] + (['context'] if m.context else [])
            before = clone(st)
            for component in components:
                altered = ds.tree(st, lambda t:t.flip(0).contiguous()) if component == 'whole' else ds.ablate(m, st) if component == 'protected_removed' else swap_component(m, st, component, keys)
                zz, _, _, _ = route.run(query, altered)
                record['interventions']['swap_'+component] = scored(zz, y)
                if component == 'whole':
                    assert torch.equal(zz.argmax(-1), z.argmax(-1).flip(0))
                if arm == 'A0' and component == 'protected_removed':
                    assert torch.equal(zz, z)
            # Verify intervention construction never altered recipient state.
            def leaves(v):
                if torch.is_tensor(v):return [v]
                if v is None:return []
                return [t for a in v for t in leaves(a)]
            assert all(torch.equal(a,b) for a,b in zip(leaves(st),leaves(before)))
            if arm != 'A0':
                for name, fields in [('query_role',(0,)), ('query_key',(1,)), ('query_role_key',(0,1))]:
                    zz, _, _, _ = route.run(query, st, qlab, fields)
                    record['interventions'][name] = scored(zz, y)
                for name, fields in [('write_role_key',(0,1)), ('write_role_key_payload',(0,1,2))]:
                    _, ws, _, _ = route.run(x[:,:-q], labels=lab[:,:-q], fields=fields)
                    zz, _, _, _ = route.run(query, ws)
                    record['interventions'][name] = scored(zz,y)
                    zz, _, _, _ = route.run(query, ws, qlab, (0,1))
                    record['interventions'][name+'_query_role_key'] = scored(zz,y)
            rows.append(record)
        print(json.dumps({'progress':arm,'seed':seed,'length':panel['length'],'task':panel['task'],'held':panel['held'],'pairs':len(rows),'seconds':time.monotonic()-start}),flush=True)
    route.close()
    result = {'arm':arm,'seed':seed,'checkpoint':receipt,'preflight':preflight,
              'runtime_seconds':time.monotonic()-start,'cpu_seconds':time.process_time()-cpu,
              'torch':str(torch.__version__),'numpy':np.__version__,'python':platform.python_version(),
              'threads':torch.get_num_threads(),'rows':rows,'suffix_observations':collisions}
    dest=args.out / f'{arm}-{seed}.json';dest.write_text(json.dumps(result,indent=2))
    print(json.dumps({'completed':str(dest),'pairs':len(rows),'seconds':result['runtime_seconds']}),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--arm',choices=('U','U_ctx','A0'),required=True);p.add_argument('--seed',type=int,choices=ds.SEEDS,required=True);p.add_argument('--n',type=int,default=4)
    a=p.parse_args();assert 1 <= a.n <= 32
    a.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    manifest=a.inputs/'corpus'/'manifest.json';man=json.loads(manifest.read_text())
    assert man['split']=='train'
    for name, expected in man['files'].items():
        if name.startswith('dev'):
            assert digest(manifest.parent/name)==expected,name
    with torch.inference_mode():run_model(a,a.arm,a.seed)

if __name__=='__main__':main()
