"""One checkpoint-compatible contextual COG reference, with compact session state.

No oracle controls, retraining, new parameterization, or semantic qualification.
The supplied model must be the verified U_ctx Router restored by load_terminal.
"""
import torch
import run as experiment

class ContextualCOGReference:
    def __init__(self, model, checkpoint_sha):
        if model.arm != 'U_ctx' or not model.context:
            raise ValueError('This reference profile requires the original U_ctx checkpoint')
        if len(checkpoint_sha) != 64 or any(c not in '0123456789abcdef' for c in checkpoint_sha):
            raise ValueError('A verified SHA-256 checkpoint identity is required')
        self.model=model.eval()
        self.checkpoint_sha=checkpoint_sha
        self.state=None
        self.tokens=0
        self.batch=None

    @torch.inference_mode()
    def feed(self, tokens):
        if tokens.ndim!=2 or tokens.dtype!=torch.long or tokens.shape[1]==0:
            raise ValueError('Expected a nonempty [batch, bytes] int64 tensor')
        if int(tokens.min())<0 or int(tokens.max())>255:
            raise ValueError('Byte ids must be in 0..255')
        if self.batch is not None and len(tokens)!=self.batch:
            raise ValueError('Reset the session before changing batch size')
        z,state,_=experiment.ds.prefix(self.model,tokens,self.state)
        # A contiguous tensor can still be a view of a larger allocation. Clone
        # every carried tensor so views cannot retain complete scan chunks.
        self.state=experiment.clone(state)
        self.batch=len(tokens);self.tokens+=tokens.shape[1]
        return z

    def reset(self):
        self.state=None;self.tokens=0;self.batch=None

    def snapshot(self):
        return {'version':1,'checkpoint_sha':self.checkpoint_sha,'tokens':self.tokens,
                'batch':self.batch,'state':experiment.clone(self.state)}

    def restore(self,snapshot):
        if snapshot['version']!=1 or snapshot['checkpoint_sha']!=self.checkpoint_sha:
            raise ValueError('Snapshot version or checkpoint identity mismatch')
        state=snapshot['state'];batch=snapshot['batch'];tokens=snapshot['tokens']
        if not isinstance(tokens,int) or tokens<0:
            raise ValueError('Invalid processed-byte count')
        if state is None:
            if tokens!=0 or batch is not None:raise ValueError('Inconsistent empty snapshot')
        else:
            if not isinstance(batch,int) or batch<1 or tokens<1:raise ValueError('Invalid session dimensions')
            ns,context=state;layers,last,sides=ns
            if len(layers)!=2 or len(sides)!=2:raise ValueError('Invalid layer count')
            checks=[(last,(batch,4),torch.long),(context,(batch,64),torch.float32)]
            for fast,mem in layers:checks.extend([(fast,(batch,128),torch.float32),(mem,(batch,32,8),torch.float32)])
            for slow,reflection in sides:checks.extend([(slow,(batch,8),torch.float32),(reflection,(batch,8),torch.float32)])
            for t,shape,dtype in checks:
                if not torch.is_tensor(t) or tuple(t.shape)!=shape or t.dtype!=dtype or not torch.isfinite(t).all():
                    raise ValueError('Snapshot tensor schema mismatch')
        self.state=experiment.clone(state);self.tokens=tokens;self.batch=batch
