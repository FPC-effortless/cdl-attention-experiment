"""Compact values plus explicit per-tensor layout for diagnostic replay.

Cloning a tensor to CPU can change its strides and storage offset.  These
helpers save logical values independently, then reconstruct the original
shape/stride/offset on a new allocation.  They do not preserve sharing between
different captured tensors, allocation alignment, or an original autograd graph.
No bytes from unused source storage are captured.  Replay holes are zero-filled.
"""

import math

import torch


MAX_LOGICAL_BYTES = 256 * 1024 * 1024
MAX_STORAGE_BYTES = 512 * 1024 * 1024
MAX_OVERLAP_ELEMENTS = 8 * 1024 * 1024
_DTYPES = {str(dtype): dtype for dtype in (
    torch.float16, torch.bfloat16, torch.float32, torch.float64,
    torch.complex64, torch.complex128, torch.bool, torch.uint8,
    torch.int8, torch.int16, torch.int32, torch.int64,
)}


def _dtype(value):
    key = str(value)
    if key not in _DTYPES:
        raise ValueError("Unsupported capture dtype: " + key)
    return _DTYPES[key]


def _plain_nonnegative(value, label):
    if type(value) is not int or value < 0 or value > (2**63 - 1):
        raise ValueError(label + " must be a nonnegative signed-64-bit integer")
    return value


def _layout(metadata, values, output_dtype):
    if not isinstance(metadata, dict):
        raise ValueError("Tensor metadata must be a dictionary")
    required = {"shape", "stride", "storage_offset", "dtype", "requires_grad"}
    if not required.issubset(metadata):
        raise ValueError("Incomplete tensor metadata")
    if not isinstance(metadata["shape"], (list, tuple)) or not isinstance(metadata["stride"], (list, tuple)):
        raise ValueError("shape and stride must be integer sequences")
    shape = tuple(_plain_nonnegative(x, "shape") for x in metadata["shape"])
    stride = tuple(_plain_nonnegative(x, "stride") for x in metadata["stride"])
    offset = _plain_nonnegative(metadata["storage_offset"], "storage_offset")
    if len(shape) != len(stride) or len(shape) > 64:
        raise ValueError("Invalid shape/stride rank")
    if type(metadata["requires_grad"]) is not bool:
        raise ValueError("requires_grad metadata must be Boolean")
    if shape != tuple(values.shape) or _dtype(metadata["dtype"]) != values.dtype:
        raise ValueError("Captured values do not match source shape/dtype metadata")
    count = math.prod(shape)
    itemsize = torch.empty((), dtype=output_dtype).element_size()
    if count * max(values.element_size(), itemsize) > MAX_LOGICAL_BYTES:
        raise ValueError("Logical tensor exceeds the diagnostic allocation limit")
    # An empty view has no addressed elements.  Still bound its declared offset.
    span = offset + 1 + sum((size - 1) * step for size, step in zip(shape, stride)) if count else 0
    if max(span, offset) * itemsize > MAX_STORAGE_BYTES:
        raise ValueError("Declared tensor storage exceeds the diagnostic allocation limit")
    return shape, stride, offset, span


def tensor_metadata(t):
    """Return JSON-safe layout metadata; None represents an absent state."""
    if t is None:
        return None
    if not isinstance(t, torch.Tensor) or t.layout != torch.strided:
        raise ValueError("Only strided tensors can be captured")
    if t.is_quantized or t.is_conj() or t.is_neg():
        raise ValueError("Quantized/conjugate/negative-bit views are unsupported")
    _dtype(t.dtype)
    return {"shape": list(t.shape), "stride": list(t.stride()),
            "storage_offset": t.storage_offset(), "dtype": str(t.dtype),
            "requires_grad": t.requires_grad}


def capture_tensor(t):
    """Return compact detached CPU values and their original layout metadata."""
    metadata = tensor_metadata(t)
    if metadata is None:
        return None
    _layout(metadata, t, t.dtype)
    return {"values": t.detach().cpu().contiguous().clone(), "metadata": metadata}


def _same_bits(left, right):
    """Elementwise equality including NaN payloads and the sign of zero."""
    width = left.element_size()
    aa = left.contiguous().reshape(-1).view(torch.uint8).reshape(-1, width)
    bb = right.contiguous().reshape(-1).view(torch.uint8).reshape(-1, width)
    return aa.eq(bb).all(dim=-1).reshape(left.shape)


def _nonoverlapping(shape, stride):
    # Sufficient criterion for disjoint addressed ranges; covers contiguous,
    # permuted, and gapped layouts.  Other layouts take the explicit index path.
    extent = 1
    for step, size in sorted((step, size) for size, step in zip(shape, stride) if size > 1):
        if step < extent:
            return False
        extent += (size - 1) * step
    return True


def restore_tensor(values, metadata, device="cuda", dtype=None, requires_grad=False):
    """Restore source layout on fresh storage, optionally promoting its dtype.

    Conflicting values at overlapping storage locations are rejected before any
    dtype conversion could hide the conflict.  Zero-stride expansions are
    supported.  An explicit ``requires_grad=True`` returns a new autograd leaf;
    the source tensor's graph and inter-tensor aliases are not reconstructed.
    """
    if values is None or metadata is None:
        if values is not None or metadata is not None:
            raise ValueError("Absent tensor requires both values and metadata to be None")
        return None
    if not isinstance(values, torch.Tensor) or values.layout != torch.strided:
        raise ValueError("Captured values must be a strided tensor")
    if type(requires_grad) is not bool:
        raise ValueError("requires_grad must be Boolean")
    output_dtype = _dtype(metadata.get("dtype") if dtype is None and isinstance(metadata, dict) else dtype)
    shape, stride, offset, span = _layout(metadata, values, output_dtype)
    if requires_grad and not (output_dtype.is_floating_point or output_dtype.is_complex):
        raise ValueError("Gradient replay requires a floating or complex dtype")
    source = values.detach().cpu()
    compact_shape = list(shape)
    # Copying directly into expanded views is invalid.  Check their repeated
    # logical values first, then write only one representative per zero stride.
    for axis, (size, step) in enumerate(zip(shape, stride)):
        if step == 0 and size > 1:
            first = source.narrow(axis, 0, 1)
            if not bool(_same_bits(source, first.expand_as(source)).all()):
                raise ValueError("Conflicting values in zero-stride capture")
            source = first
            compact_shape[axis] = 1
    compact_shape = tuple(compact_shape)
    flat = torch.zeros(span, dtype=output_dtype, device=device)
    view = torch.as_strided(flat, shape, stride, offset)
    if math.prod(shape):
        if _nonoverlapping(compact_shape, stride):
            destination = torch.as_strided(flat, compact_shape, stride, offset)
            destination.copy_(source.to(device=device, dtype=output_dtype))
        else:
            count = math.prod(compact_shape)
            if count > MAX_OVERLAP_ELEMENTS:
                raise ValueError("Overlapping capture exceeds the diagnostic index limit")
            indices = torch.full(compact_shape, offset, dtype=torch.int64)
            for axis, (size, step) in enumerate(zip(compact_shape, stride)):
                axis_shape = [1] * len(compact_shape)
                axis_shape[axis] = size
                indices += (torch.arange(size, dtype=torch.int64) * step).reshape(axis_shape)
            ordered, permutation = indices.reshape(-1).sort()
            ordered_values = source.reshape(-1)[permutation]
            duplicate = ordered[1:].eq(ordered[:-1])
            if bool((duplicate & ~_same_bits(ordered_values[1:], ordered_values[:-1])).any()):
                raise ValueError("Conflicting values at overlapping storage locations")
            first = torch.cat((torch.ones(1, dtype=torch.bool), ~duplicate))
            flat.index_copy_(0, ordered[first].to(device),
                             ordered_values[first].to(device=device, dtype=output_dtype))
    return view.detach().requires_grad_(requires_grad)
