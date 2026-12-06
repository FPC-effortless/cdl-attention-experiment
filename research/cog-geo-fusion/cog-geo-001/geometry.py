"""Engineering reference: bounded projected envelopes, not a trained COG model."""
from dataclasses import dataclass
import torch

@dataclass(frozen=True)
class Envelope:
    lo: torch.Tensor   # [..., G, K]
    hi: torch.Tensor
    occupied: torch.Tensor  # [..., G]

    @classmethod
    def empty(cls, batch, groups, projections, *, device=None, dtype=torch.float32):
        z = torch.zeros(batch, groups, projections, device=device, dtype=dtype)
        return cls(z, z.clone(), torch.zeros(batch, groups, device=device, dtype=torch.bool))

    def diversity(self):
        return torch.where(self.occupied, (self.hi-self.lo).mean(-1), 0.)

    def marginal(self, z):
        z = z.unsqueeze(-2)
        cost = ((z-self.hi).relu() + (self.lo-z).relu()).mean(-1)
        return torch.where(self.occupied, cost, 0.)

    def write(self, z, group, reset=None):
        """Functional update of one group per batch; reset selected group on replacement."""
        selected = torch.arange(self.lo.shape[-2], device=z.device) == group.unsqueeze(-1)
        fresh = ~self.occupied
        if reset is not None:
            fresh = fresh | (selected & reset.unsqueeze(-1))
        z = z.unsqueeze(-2)
        lo = torch.where(fresh.unsqueeze(-1), z, torch.minimum(self.lo, z))
        hi = torch.where(fresh.unsqueeze(-1), z, torch.maximum(self.hi, z))
        return Envelope(torch.where(selected.unsqueeze(-1), lo, self.lo),
                        torch.where(selected.unsqueeze(-1), hi, self.hi),
                        self.occupied | selected)


def route(logits, z, env, penalty=0.1):
    """No gold group labels. Hard route for inference only; training needs a gradient estimator."""
    return (logits - penalty * env.marginal(z)).argmax(-1)
