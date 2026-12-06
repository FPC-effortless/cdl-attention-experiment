"""Forward-only linear residual fitting with an explicit protected subspace.

This implements the December 5 COG-021 handoff's *local* constraint.  With
input rows ``X``, desired residual output rows ``R``, and protected direction
columns ``Q``, the returned update minimizes

    ||X @ deltaW.T - R||_F**2 + ridge * ||deltaW||_F**2,
    subject to deltaW @ Q == 0.

The objective uses a SUM, not a mean.  Thus changing sample count without
changing ``ridge`` changes effective regularization.  All solving and rank
decisions use FP64, and returned updates are FP64 and detached.  There is no
model mutation, optimizer, backpropagation, or implicit bias update.  A caller
that intends to fit bias must explicitly append a constant input feature and
include that feature in the protection definition.

The guarantee applies only to the specified linear map and subspace.  It is
not a guarantee about other examples, other layers, nonlinear downstream
behavior, or general capability retention.  Casting or adding the update to
an FP32 model introduces rounding that must be measured by the caller.
"""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor


def _matrix(name: str, value: Tensor, *, rows: int | None = None) -> None:
    if not isinstance(value, Tensor) or value.ndim != 2:
        raise ValueError(f"{name} must be a rank-two tensor")
    if rows is not None and value.shape[0] != rows:
        raise ValueError(f"{name} must have {rows} rows")
    if not value.is_floating_point() or not torch.isfinite(value).all():
        raise ValueError(f"{name} must contain finite floating-point values")


def _max_abs(value: Tensor) -> float:
    return float(value.abs().max()) if value.numel() else 0.0


@torch.no_grad()
def protection_complement(
    Q: Tensor | None, dimension: int, *, device: torch.device | str = "cpu",
    rtol: float = 1e-10,
) -> tuple[Tensor, Tensor, dict[str, Any]]:
    """Return an orthonormal protected basis, its complement, and rank receipt.

    ``Q`` need not be orthonormal or full column rank.  Its numerical rank is
    the number of singular values strictly greater than ``rtol * sigma_max``.
    An empty or all-zero ``Q`` protects no directions; a full-row-rank ``Q``
    leaves an empty complement and permits only the zero update.
    """
    if dimension < 1 or not math.isfinite(rtol) or rtol <= 0:
        raise ValueError("dimension must be positive and rtol must be finite and positive")
    if Q is None:
        Q = torch.empty(dimension, 0, dtype=torch.float64, device=device)
    _matrix("Q", Q, rows=dimension)
    Q64 = Q.detach().to(device=device, dtype=torch.float64)
    if Q64.shape[1] == 0:
        U = torch.eye(dimension, dtype=torch.float64, device=device)
        singular = torch.empty(0, dtype=torch.float64, device=device)
        threshold, rank = 0.0, 0
    else:
        U, singular, _ = torch.linalg.svd(Q64, full_matrices=True)
        threshold = rtol * float(singular[0])
        rank = int((singular > threshold).sum())
    protected, complement = U[:, :rank], U[:, rank:]
    return protected, complement, {
        "protection_columns": Q64.shape[1],
        "protected_rank": rank,
        "free_dimension": dimension - rank,
        "rank_rtol": rtol,
        "rank_threshold": threshold,
        "protection_singular_values": singular.tolist(),
        "orthogonality_max_abs": _max_abs(protected.T @ complement),
    }


@torch.no_grad()
def fit_delta(
    X: Tensor, R: Tensor, Q: Tensor | None = None, *, ridge: float = 1e-3,
    rtol: float = 1e-10,
) -> tuple[Tensor, dict[str, Any]]:
    """Fit a constrained linear residual update without changing its inputs.

    Returns ``(deltaW, diagnostics)``, where ``deltaW`` has shape
    ``[output_dimension, input_dimension]``.  ``ridge`` is the coefficient in
    the sum-of-squared-errors objective stated in this module's docstring.
    """
    _matrix("X", X)
    _matrix("R", R, rows=X.shape[0])
    if X.shape[0] == 0 or X.shape[1] == 0 or R.shape[1] == 0:
        raise ValueError("X and R must have nonzero sample and feature dimensions")
    if not math.isfinite(ridge) or ridge <= 0:
        raise ValueError("ridge must be finite and strictly positive")
    X64 = X.detach().to(dtype=torch.float64)
    R64 = R.detach().to(device=X.device, dtype=torch.float64)
    protected, N, receipt = protection_complement(
        Q, X.shape[1], device=X.device, rtol=rtol,
    )
    Z = X64 @ N
    if N.shape[1]:
        gram = Z.T @ Z + ridge * torch.eye(N.shape[1], dtype=torch.float64, device=X.device)
        rhs = Z.T @ R64
        C = torch.linalg.solve(gram, rhs)
        deltaW = C.T @ N.T
        stationary = gram @ C - rhs
        stationarity_relative = float(torch.linalg.vector_norm(stationary)) / max(
            float(torch.linalg.vector_norm(rhs)), torch.finfo(torch.float64).tiny,
        )
        gram_condition = float(torch.linalg.cond(gram))
    else:
        # Avoid solve/condition-number operations on an empty system.
        deltaW = torch.zeros(R.shape[1], X.shape[1], dtype=torch.float64, device=X.device)
        stationary = torch.empty(0, dtype=torch.float64, device=X.device)
        stationarity_relative, gram_condition = 0.0, None
    error = X64 @ deltaW.T - R64
    residual_ss = float(error.square().sum())
    update_ss = float(deltaW.square().sum())
    protected_error = deltaW @ protected
    raw_error = deltaW @ Q.to(device=X.device, dtype=torch.float64) if Q is not None else protected_error
    receipt.update({
        "objective": "sum_squared_residual_plus_ridge_times_update_squared_norm",
        "samples": X.shape[0],
        "input_dimension": X.shape[1],
        "output_dimension": R.shape[1],
        "dtype": "float64",
        "ridge": ridge,
        "baseline_residual_sum_squares": float(R64.square().sum()),
        "fitted_residual_sum_squares": residual_ss,
        "update_squared_norm": update_ss,
        "penalized_objective": residual_ss + ridge * update_ss,
        "normal_equation_residual_max_abs": _max_abs(stationary),
        "normal_equation_residual_relative_norm": stationarity_relative,
        "normal_matrix_condition": gram_condition,
        "protected_basis_update_max_abs": _max_abs(protected_error),
        "original_Q_update_max_abs": _max_abs(raw_error),
        "autograd_used": False,
        "implicit_bias_update": False,
    })
    if not torch.isfinite(deltaW).all():
        raise RuntimeError("nonfinite ridge solution")
    return deltaW, receipt


@torch.no_grad()
def retention_subspace(features: Tensor, rank: int) -> tuple[Tensor, dict[str, Any]]:
    """Return a fixed-rank, uncentered principal subspace of input rows.

    Rank must be declared by the caller before evaluation.  These are input
    directions, not protected examples: a held-out feature with a component
    outside this subspace may change.  Use a complete row-span basis when all
    calibration retention rows must be protected, and report its rank.
    """
    _matrix("features", features)
    if features.shape[0] == 0 or features.shape[1] == 0:
        raise ValueError("features must be nonempty")
    if not isinstance(rank, int) or not 0 <= rank <= min(features.shape):
        raise ValueError("rank must be an integer between zero and min(features.shape)")
    _, singular, Vh = torch.linalg.svd(features.detach().double(), full_matrices=False)
    total = float(singular.square().sum())
    covered = float(singular[:rank].square().sum())
    return Vh[:rank].T.contiguous(), {
        "method": "uncentered_svd",
        "declared_rank": rank,
        "samples": features.shape[0],
        "input_dimension": features.shape[1],
        "singular_values": singular.tolist(),
        "calibration_energy_fraction": covered / total if total else 0.0,
        "all_examples_protected": False,
    }
