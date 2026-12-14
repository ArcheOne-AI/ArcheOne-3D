"""Rotation ops."""

from __future__ import annotations

import math

import torch
from torch import Tensor

DEFAULT_ACOS_BOUND: float = 1.0 - 1e-4


def _acos_linear_approximation(x: Tensor, x0: float) -> Tensor:
    return (x - x0) * _dacos_dx(x0) + math.acos(x0)


def _dacos_dx(x: float) -> float:
    return (-1.0) / math.sqrt(1.0 - x * x)


def acos_linear_extrapolation(
    x: Tensor,
    bounds: tuple[float, float] = (-DEFAULT_ACOS_BOUND, DEFAULT_ACOS_BOUND),
) -> Tensor:
    """Implements arccos(x) with linear extrapolation outside (-1, 1)."""
    lower_bound, upper_bound = bounds

    if lower_bound > upper_bound:
        raise ValueError(
            "lower bound has to be smaller or equal to upper bound."
        )

    if lower_bound <= -1.0 or upper_bound >= 1.0:
        raise ValueError(
            "Both lower bound and upper bound have to be within (-1, 1)."
        )

    acos_extrap = torch.empty_like(x)
    x_upper = x >= upper_bound
    x_lower = x <= lower_bound
    x_mid = (~x_upper) & (~x_lower)

    acos_extrap[x_mid] = torch.acos(x[x_mid])
    acos_extrap[x_upper] = _acos_linear_approximation(x[x_upper], upper_bound)
    acos_extrap[x_lower] = _acos_linear_approximation(x[x_lower], lower_bound)

    return acos_extrap


def so3_rotation_angle(
    R: Tensor,
    eps: float = 1e-4,
    cos_angle: bool = False,
    cos_bound: float = 1e-4,
) -> Tensor:
    """Calculates angles (in radians) of a batch of rotation matrices."""
    _, dim1, dim2 = R.shape
    if dim1 != 3 or dim2 != 3:
        raise ValueError("Input has to be a batch of 3x3 Tensors.")

    rot_trace = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]

    if ((rot_trace < -1.0 - eps) + (rot_trace > 3.0 + eps)).any():
        raise ValueError(
            "A matrix has trace outside valid range [-1-eps,3+eps]."
        )

    phi_cos = (rot_trace - 1.0) * 0.5

    if cos_angle:
        return phi_cos
    else:
        if cos_bound > 0.0:
            bound = 1.0 - cos_bound
            return acos_linear_extrapolation(phi_cos, (-bound, bound))
        else:
            return torch.acos(phi_cos)


def so3_relative_angle(
    R1: Tensor,
    R2: Tensor,
    cos_angle: bool = False,
    cos_bound: float = 1e-4,
    eps: float = 1e-4,
) -> Tensor:
    """Calculates the relative angle between pairs of rotation matrices."""
    R12 = torch.bmm(R1, R2.permute(0, 2, 1))
    return so3_rotation_angle(
        R12, cos_angle=cos_angle, cos_bound=cos_bound, eps=eps
    )
