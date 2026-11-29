"""Restore one 022 trained COG checkpoint from the packaged manifest."""
from contextual import *
import hashlib
def load_checkpoint(directory,seed,start):
    directory=Path(directory);manifest=json.loads((directory/'manifest.json').read_text())
    item=manifest['models'][f'{seed}-{start}'];path=directory/item['filename']
    if hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:raise ValueError('checkpoint digest mismatch')
    m=s.old.build_model('C',seed)
    if item['context_weight']:patch(m,item['context_weight'])
    m.load_state_dict(torch.load(path,weights_only=True));return m.eval()
