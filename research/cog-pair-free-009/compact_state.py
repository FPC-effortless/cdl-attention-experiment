"""Compact returned inference state without changing its values or layout API."""
import torch


def compact_state(state):
    """Copy only views retaining excess storage or noncontiguous tensors.

    This does not compact any autograd graph or training history. Call at an
    inference handoff (after prefill), and include copies in latency measures.
    """
    if isinstance(state, torch.Tensor):
        logical = state.numel() * state.element_size()
        if not state.is_contiguous() or state.untyped_storage().nbytes() > logical:
            return state.clone(memory_format=torch.contiguous_format)
        return state
    if isinstance(state, tuple):
        return tuple(compact_state(value) for value in state)
    if isinstance(state, list):
        return [compact_state(value) for value in state]
    if state is None:
        return None
    raise TypeError(type(state))


def state_storage(state):
    tensors = []
    def visit(value):
        if isinstance(value, torch.Tensor):
            tensors.append(value)
        elif isinstance(value, (tuple, list)):
            for item in value:
                visit(item)
        elif value is not None:
            raise TypeError(type(value))
    visit(state)
    stores = {(str(value.device), value.untyped_storage().data_ptr()): value.untyped_storage().nbytes()
              for value in tensors}
    return dict(logical_bytes=sum(value.numel()*value.element_size() for value in tensors),
                unique_backing_bytes=sum(stores.values()))
