"""COG serving handoff: project the last token and release oversized state views."""
from torch.nn import functional as F
from variants import hidden
from state_compaction import compact_state

def advance(model, tokens, state=None, compact=True):
    """Advance a nonempty token block; return last-token logits and carried state.

    Call within torch.inference_mode() when serving. The caller replaces its old
    state with the returned value; keeping both defeats reclamation. This wrapper
    changes neither recurrence nor values, and adds no token-history cache.
    """
    h,new_state=hidden(model,tokens,state)
    logits=F.linear(h[:,-1],model.core.emb.weight)
    return logits, compact_state(new_state) if compact else new_state
