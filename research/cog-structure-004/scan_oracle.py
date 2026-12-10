"""Independent serial oracle for the native scalar recurrence.

This module is diagnostic code, not a candidate production scan.  It deliberately
does not import the runtime's affine hierarchy, prefix operator, or backward.
Every time step evaluates ``state = a * state + (1 - a) * z`` directly.

The analytical VJP uses a second literal loop in reverse time.  FP64 evaluation
is a higher-precision reference, not an exact-real-arithmetic proof and not a
substitute for the unchanged CUDA qualification gate.
"""

import torch


def _prepare(z, a, s):
    if z.ndim != 3 or z.shape != a.shape or z.shape[1] < 1:
        raise ValueError("Expected matching nonempty [batch,time,width] z and a")
    if not z.is_floating_point() or z.dtype != a.dtype or z.device != a.device:
        raise ValueError("z and a must have the same floating dtype and device")
    dtype = torch.float32 if z.dtype in (torch.float16, torch.bfloat16) else z.dtype
    if s is not None:
        if s.shape != (z.shape[0], z.shape[2]) or s.device != z.device:
            raise ValueError("Incoming state must have shape [batch,width] on z's device")
        if not s.is_floating_point():
            raise ValueError("Incoming state must be floating point")
    state = z.new_zeros((z.shape[0], z.shape[2]), dtype=dtype) if s is None else s.to(dtype)
    return z.to(dtype), a.to(dtype), state


def _serial_values(z, a, state):
    values = []
    for index in range(z.shape[1]):
        state = a[:, index] * state + (1 - a[:, index]) * z[:, index]
        values.append(state)
    return torch.stack(values, dim=1)


def serial_scalar_scan(z, a, s=None, reverse=True):
    """Return all serial states and a compact terminal state.

    ``reverse`` is accepted solely for compatibility with ``runtime.scalar_scan``;
    this implementation always uses ordinary autograd through the serial loop.
    Half-precision operands accumulate in FP32, matching the scalar runtime's
    output convention.  The return sequence has z's dtype; terminal state keeps
    the accumulation dtype.
    """
    del reverse
    zz, aa, state = _prepare(z, a, s)
    values = _serial_values(zz, aa, state)
    return values.to(z.dtype), values[:, -1].clone()


@torch.no_grad()
def analytic_scalar_vjp(z, a, s, dy, dlast=None):
    """Independent first-order VJP for both outputs of ``serial_scalar_scan``.

    For sequence cotangent ``dy`` and terminal cotangent ``dlast``, use
    ``lambda[t] = dy[t] + a[t+1] * lambda[t+1]``.  ``dlast`` is added at the
    final step.  Derivatives are ``dz=(1-a)*lambda``,
    ``da=(previous_state-z)*lambda``, and ``ds=a[0]*lambda[0]``.

    Return ``(dz, da, ds)`` in the corresponding input dtypes.  ``ds`` is None
    when no incoming-state input exists.  This function intentionally supplies
    no higher-order autograd graph.
    """
    zz, aa, initial = _prepare(z, a, s)
    if dy.shape != z.shape or dy.device != z.device or not dy.is_floating_point():
        raise ValueError("Sequence cotangent must match the output shape and device")
    if dlast is not None:
        if (dlast.shape != initial.shape or dlast.device != z.device
                or not dlast.is_floating_point()):
            raise ValueError("Terminal cotangent must match the terminal shape and device")
    values = _serial_values(zz, aa, initial)
    # The sequence is cast back to z.dtype by the forward function, so its
    # cotangent must pass through that output dtype before accumulation.
    ddy = dy.to(z.dtype).to(zz.dtype)
    pending = torch.zeros_like(initial) if dlast is None else dlast.to(zz.dtype)
    dz = torch.empty_like(zz)
    da = torch.empty_like(aa)
    for index in range(z.shape[1] - 1, -1, -1):
        lam = ddy[:, index] + pending
        previous = initial if index == 0 else values[:, index - 1]
        dz[:, index] = (1 - aa[:, index]) * lam
        da[:, index] = (previous - zz[:, index]) * lam
        pending = aa[:, index] * lam
    ds = None if s is None else pending.to(s.dtype)
    return dz.to(z.dtype), da.to(a.dtype), ds
