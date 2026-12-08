"""Pointwise loss terms for constraints ``c >= eps``.
"""

import torch
from torch import Tensor
from torch.nn.functional import relu


def hinge(c: Tensor, eps: float, p: float) -> Tensor:
    """Hinge penalty ``relu(eps - c)^p / p``."""
    return relu(eps - c).pow(p) / p


def slack_residual(c: Tensor, s: Tensor, transform: str, softness: float) -> Tensor:
    """Residual ``R(c, s)`` between a constraint profile and a neural slack variable.

    Parameters
    ----------
    c : Tensor
        Constraint profile.
    s : Tensor
        Neural slack variable, ``s >= eps > 0``.
    transform : str
        ``'identity'`` (``c - s``), ``'asinh'`` (``sigma asinh(c/sigma) - sigma asinh(s/sigma)``)
        or ``'asinh-feasible'`` (the asinh on non-negative values and the identity on negative ones).
    softness : float
        The scale ``sigma``; unused by ``'identity'``.

    Returns
    -------
    Tensor
        Pointwise residual.
    """
    if transform == "identity":
        return c - s
    if transform == "asinh":
        return softness * (torch.asinh(c / softness) - torch.asinh(s / softness))
    if transform == "asinh-feasible":
        return _asinh_feasible(c, softness) - _asinh_feasible(s, softness)
    raise KeyError(transform)


def _asinh_feasible(x: Tensor, softness: float) -> Tensor:
    return torch.where(x >= 0, softness * torch.asinh(x / softness), x)


def slack_loss(c: Tensor, s: Tensor, transform: str, softness: float, p: float) -> Tensor:
    """Pointwise slack loss ``|R(c, s)|^p / p``, see :func:`slack_residual`."""
    return slack_residual(c, s, transform, softness).abs().pow(p) / p


def lagrangian(lam: Tensor, c: Tensor, eps: float) -> Tensor:
    """Lagrangian term ``lam (eps - c)``."""
    return lam * (eps - c)


def alm_phr(lam: Tensor, c: Tensor, eps: float, rho: float) -> Tensor:
    """Powell-Hestenes-Rockafellar augmented Lagrangian term.

    ``(relu(lam - rho (c - eps))^2 - lam^2) / (2 rho)``; the gradient in ``c`` vanishes
    where ``c - eps > lam / rho``.
    """
    return (relu(lam - rho * (c - eps)).square() - lam.square()) / (2 * rho)


def ema_step(s: Tensor, c: Tensor, eps: float, rate: float) -> Tensor:
    """EMA target update ``lerp(s, max(c, eps), rate)`` toward the projection of ``c``."""
    return torch.lerp(s, c.clamp(min=eps), rate)
