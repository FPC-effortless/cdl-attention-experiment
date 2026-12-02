"""Reconstruct the audited COG-040 language-family build; replace only its FFNs."""
from pathlib import Path
import hashlib
import torch
from grouped_ffn import GroupedCogFFN

ROOT = Path(__file__).resolve().parent
CHECKPOINT_SHA256 = '54f5195d2f7f9b09055810f10a1f4eb1e2d81ce983939ec1bccb0963093305e9'
DEFAULT_CHECKPOINT = ROOT.parent / 'source/replication/seed_8242/terminal/cog040-current-tinystories/cog-8242.resume.pt'
FACTORY_SHA256 = '20782865cf7b591f2a5bf5f55f9775d27c8543a8348dd35f6d9a31919a1622a0'

def sha(path):
    with open(path, 'rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()

def build_reference():
    path = ROOT / 'reference/tinystories_recipe_intake/parameter_budget.py'
    if sha(path) != FACTORY_SHA256:
        raise ValueError('Audited factory hash mismatch')
    ns = {'__file__': str(path)}
    exec(compile(path.read_text().split('out = []', 1)[0], str(path), 'exec'), ns)
    model = ns['m'](64, 1690, 2)
    assert sum(p.numel() for p in model.parameters()) == 3745866
    assert model.kinds == 'HH' and not model.with_side
    return model

def load_reference(path=DEFAULT_CHECKPOINT):
    path = Path(path)
    if sha(path) != CHECKPOINT_SHA256:
        raise ValueError('Audited seed-8242 checkpoint hash mismatch')
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = build_reference()
    model.load_state_dict(checkpoint['model'], strict=True)
    receipt = {k: checkpoint[k] for k in ('identity', 'steps', 'exposure')}
    receipt['checkpoint_sha256'] = CHECKPOINT_SHA256
    return model, receipt

def convert_ffns(model, mode='all_groups', active_groups=2, router_seed=40040):
    """In-place module replacement; source checkpoint/optimizer are never overwritten.

    The original optimizer state is NOT migrated. Create a new optimizer after
    conversion. Mode/configuration must accompany grouped state_dict checkpoints.
    """
    for i, block in enumerate(model.core.blocks):
        block.ff = GroupedCogFFN.from_sequential(
            block.ff, groups=10, mode=mode, active_groups=active_groups,
            router_seed=router_seed+i)
    return model

def hidden(model, x, state=None):
    h, last, ax = model.local(x, model.core.emb, None if state is None else state[1])
    states = []
    for i, block in enumerate(model.core.blocks):
        h, st = block(h, ax, model.payload_map[i], None if state is None else state[0][i])
        states.append(st)
    return model.core.norm(h), (states, last)

def leaves(state):
    if isinstance(state, torch.Tensor):
        yield state
    elif isinstance(state, (tuple, list)):
        for part in state:
            yield from leaves(part)

def state_bytes(state):
    tensors = list(leaves(state))
    stores = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in tensors}
    return {'logical_bytes': sum(t.numel()*t.element_size() for t in tensors),
            'unique_backing_storage_bytes': sum(stores.values())}
