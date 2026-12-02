"""One prospective change: equal update-copy/action-scope payload-loss groups.

Groups come exclusively from the existing observable phase bits. No scope value,
correct candidate, new action label, feature, parameter, or state is introduced.
"""
import torch
from torch.nn import functional as F
from baseline import models, observations

REGIMES=('original','balanced_payload')
UPDATE_INDEX=observations.PHASES.index('update')
ACTION_INDEX=observations.PHASES.index('action')
assert observations.FEATURE_LAYOUT[0] == ('phase',4)

def phase_masks(features):
    return dict(update_copy=features[...,UPDATE_INDEX]>.5,
                action_scope=features[...,ACTION_INDEX]>.5)

def supervised_loss(logits,targets,masks,regime='balanced_payload',weights=None):
    if regime not in REGIMES:
        raise ValueError(regime)
    original=models.supervised_loss(logits,targets,weights)
    if regime=='original':
        return original
    _,losses,counts,correct=original
    target=targets['payload']
    active=target!=-100
    update=masks['update_copy'] & active
    action=masks['action_scope'] & active
    if (update.shape!=target.shape or action.shape!=target.shape or
        update.dtype!=torch.bool or action.dtype!=torch.bool):
        raise ValueError('Invalid observable phase masks')
    if bool((update & action).any()) or bool((active & ~(update | action)).any()):
        raise ValueError('Active payload labels must partition into update and action phases')
    scores=logits['payload']
    raw=F.cross_entropy(scores.flatten(0,1),target.flatten(),
        ignore_index=-100,reduction='none').reshape_as(target)
    update_loss=(raw*update).sum()/update.sum().clamp_min(1)
    action_loss=(raw*action).sum()/action.sum().clamp_min(1)
    # Missing groups contribute zero. Do not renormalize the other coefficient.
    losses['payload']=.5*update_loss+.5*action_loss
    weights={} if weights is None else weights
    total=sum(float(weights.get(name,1.))*losses[name] for name in logits)
    # Diagnostics are returned after constructing total, never added as losses.
    losses.update(payload_update_copy=update_loss,payload_action_scope=action_loss,
        payload_update_copy_labels=update.sum().detach(),
        payload_action_scope_labels=action.sum().detach())
    return total,losses,counts,correct

class ObservablePhaseLoss:
    """Forward pre-hook records only two existing phase masks until this loss call.

    The hook does not modify inputs, outputs, state, parameters, or RNG. A hook
    avoids copying or altering the frozen 006 training loop. It is attached in
    both loss regimes. Masks are cleared before every optimizer/checkpoint edge.
    """
    def __init__(self,regime):
        if regime not in REGIMES: raise ValueError(regime)
        self.regime,self.masks=regime,None

    def capture(self,module,args):
        if self.masks is not None:
            raise RuntimeError('Previous training forward did not consume phase masks')
        self.masks=phase_masks(args[0])

    def __call__(self,logits,targets,weights=None):
        if self.masks is None:
            raise RuntimeError('Loss requires the same forward observation phase')
        masks,self.masks=self.masks,None
        return supervised_loss(logits,targets,masks,self.regime,weights)

