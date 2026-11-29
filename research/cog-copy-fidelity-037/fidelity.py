"""Classify predictions against the passage without constraining inference."""
import numpy as np
def classify(prediction,target,mentioned,current):
    """Shapes are (answers,) for predictions/targets and (answers,values) for support sets."""
    p=np.asarray(prediction);t=np.asarray(target);mentioned=np.asarray(mentioned);current=np.asarray(current)
    if p.ndim!=1 or t.shape!=p.shape or len(mentioned)!=len(p) or len(current)!=len(p):raise ValueError('Mismatched answer shapes')
    correct=p==t;present=(p[:,None]==mentioned).any(1);active=(p[:,None]==current).any(1)
    if not (t[:,None]==current).any(1).all() or not (t[:,None]==mentioned).any(1).all():raise ValueError('Gold value missing from support')
    if (active&~present).any():raise ValueError('Current value missing from passage')
    return dict(correct=int(correct.sum()),other_current=int((~correct&active).sum()),mentioned_inactive=int((present&~active).sum()),absent=int((~present).sum()))
