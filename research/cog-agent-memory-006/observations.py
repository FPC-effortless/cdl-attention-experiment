"""Observable structured B1 packets. No teacher labels enter this encoder.

Identity routing is exact deterministic indexing, not learned physical addressing.
The five semantic read requests are a supplied protocol, not learned traversal.
"""
from __future__ import annotations
import numpy as np

OPERATIONS = ('skip', 'read', 'upsert', 'complete', 'clarify')
ACTIONS = ('start', 'wait', 'skip', 'decline', 'done', 'clarify')
HEAD_SIZES = dict(operation=5, owner=4, field=3, payload=4, action=6)
PHASES = ('update', 'read', 'action', 'delay')
SOURCES = ('user', 'executor', 'external', 'tool', 'none')
EVENTS = ('policy', 'usage', 'task', 'callback', 'query', 'distractor')
# Each tuple names a contiguous observable feature group.
FEATURE_LAYOUT = (
    ('phase',4), ('source',5), ('event_type',6), ('read_request',5),
    ('packet_field',3), ('packet_version',1), ('packet_payload',4),
    ('explicit_revision',1), ('owner_candidates',52),
    ('payload_candidates',16), ('read_receipt',24), ('query_kind',2),
)
FEATURE_DIM = sum(width for _, width in FEATURE_LAYOUT)

def onehot(index, width):
    out = np.zeros(width, np.float32)
    if index is not None and 0 <= int(index) < width:
        out[int(index)] = 1
    return out

def identity_bits(entity):
    # Identity features are not keys: exact 64-bit IDs remain in the adapter.
    return np.asarray([(int(entity) >> k) & 1 for k in range(8)], np.float32)

def encode(view):
    """Encode only the public packet, candidate list and last actual receipt."""
    packet = view['packet']
    parts = [onehot(PHASES.index(view['phase']),4),
             onehot(SOURCES.index(packet['source']),5),
             onehot(EVENTS.index(packet['event']),6),
             onehot(view.get('read_request'),5), onehot(packet.get('field'),3),
             np.asarray([packet.get('version',0)/16],np.float32),
             np.asarray(packet.get('payload',(0,0,0,0)),np.float32)/16,
             np.asarray([packet.get('revision',False)],np.float32)]
    for candidate in view['owners']:
        # Roles are public graph relations: current job/global/prerequisite A/B.
        parts += [identity_bits(candidate['entity']),
                  onehot(candidate['role'],4),
                  np.asarray([candidate['exists']],np.float32)]
    parts.append(np.asarray(view['payloads'],np.float32).reshape(-1)/16)
    receipt = view.get('receipt')
    r = np.zeros(24,np.float32)
    if receipt is not None:
        r[0] = 1; r[1] = receipt['found']
        r[2:5] = onehot(receipt['field'],3)
        r[5:13] = identity_bits(receipt['entity'])
        if receipt['found']:
            r[13] = receipt['version']/16
            r[14] = receipt['protected']; r[15] = receipt['completed']
            r[16:20] = np.asarray(receipt['payload'],np.float32)/16
            r[20:24] = onehot(receipt['candidate_index'],4)
    parts += [r, onehot(int(view.get('job') is None),2)]
    result = np.concatenate(parts).astype(np.float32,copy=False)
    assert result.shape == (FEATURE_DIM,)
    return result
