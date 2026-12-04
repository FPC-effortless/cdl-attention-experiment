"""COG-BIND-022A: single-change delta-versus-additive memory ablation.

Identical trainable parameters and initial tensors to RoleBoundCOG. Only the
memory matrix update differs. Recurrent state remains order-dependent, but
ordered-value output receives the matrix reads only.
"""
import torch
from model import RoleBoundCOG

class AdditiveRoleBoundCOG(RoleBoundCOG):
    def encode_prefix(self, keys, values, state=None, collect=False):
        if keys.ndim != 2 or keys.shape != values.shape or keys.shape[1] < 1:
            raise ValueError("expected nonempty key/value arrays")
        state = self.initial(keys) if state is None else state
        content, addresses, payloads, betas = self._record_parts(keys, values)
        recurrent = state["recurrent"]
        for i in range(keys.shape[1]):
            z, a = self.recurrence(content[:, i]).chunk(2,-1)
            a = .5 + .49*a.sigmoid()
            recurrent = a*recurrent + (1-a)*z.tanh()
        memory = state["matrix"] + torch.einsum("bnk,bnv->bkv",
                                                addresses, payloads*betas)
        return {"recurrent":recurrent, "matrix":memory}, (addresses if collect else None)

def make_model(vocab: int, seed: int, target_params: int = 24000):
    from model import make_model as make_delta
    delta = make_delta(vocab, seed, target_params)
    model = AdditiveRoleBoundCOG(vocab, delta.post[0].out_features)
    model.load_state_dict(delta.state_dict(), strict=True)
    return model
