"""Research-only exact one-event delta dispatch for an existing EventCOG.

Weights, state layout, and multi-event prefill stay unchanged. This adapter is
not a production release or a measured full-controller CUDA speedup.
"""
import hashlib
from pathlib import Path
import types

from cog_pair_free_007.pair_free_delta import serial_delta

NATIVE_SHA256 = 'eaf5ae7973957bc68330fe754a8aa6cdb1199189413fee6995aa749f809e75c8'


def bind_single_event_decode(model):
    if getattr(model, 'arm', None) != 'cog':
        raise ValueError('Expected the qualified EventCOG controller')
    if getattr(model, '_single_event_delta_bound', False):
        raise ValueError('Adapter already bound')
    bindings = []
    for block in model.blocks:
        original = block.forward.__func__
        native = original.__globals__.get('delta')
        if native is None:
            raise ValueError('Block does not use the expected native delta operation')
        source = Path(native.__code__.co_filename)
        if hashlib.sha256(source.read_bytes()).hexdigest() != NATIVE_SHA256:
            raise ValueError('Unqualified native implementation')
        counters = {'single_event_calls': 0, 'original_prefill_calls': 0}
        def dispatch(k, v, q, gate, state, chunk=32, _native=native, _counts=counters):
            if k.shape[1] == 1:
                _counts['single_event_calls'] += 1
                return serial_delta(k, v, q, gate, state)
            _counts['original_prefill_calls'] += 1
            return _native(k, v, q, gate, state, chunk=chunk)
        namespace = dict(original.__globals__)
        namespace['delta'] = dispatch
        replacement = types.FunctionType(original.__code__, namespace,
                                         original.__name__, original.__defaults__,
                                         original.__closure__)
        replacement.__kwdefaults__ = original.__kwdefaults__
        bindings.append((block, replacement, counters))
    # Validate every block before modifying the isolated model instance.
    for block, replacement, _ in bindings:
        block.forward = types.MethodType(replacement, block)
    model._single_event_delta_bound = True
    return [counters for _, _, counters in bindings]
