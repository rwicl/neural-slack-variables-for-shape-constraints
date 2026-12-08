"""Violation statistics of constraint profiles."""

import torch
from tensordict import TensorDict
from torch import Tensor


def _constraints(c: TensorDict) -> dict[str, Tensor]:
    """Scalar constraints of a profile, one ``[N]`` tensor per key and channel."""
    constraints = {}
    for k, ck in c.items():
        channels = ck.detach().flatten(end_dim=-2).unbind(-1)
        for j, cj in enumerate(channels):
            constraints[k if len(channels) == 1 else f"{k}-{j}"] = cj
    return constraints


def _min(values: Tensor) -> Tensor:
    """Minimum of the non-NaN ``values``, NaN if there are none."""
    valid = ~values.isnan()
    return values.where(valid, float("inf")).min().where(valid.any(), float("nan"))


def min_c(c: TensorDict) -> Tensor:
    """Minimum of a constraint profile over all keys and channels."""
    return torch.stack([_min(ck) for ck in _constraints(c).values()]).min()


def violations(c: TensorDict, prefix: str) -> dict[str, Tensor]:
    """Violation statistics per key and channel of a constraint profile; ``c < 0`` is a violation, NaN entries are skipped."""
    metrics = {}
    for k, ck in _constraints(c).items():
        valid = ~ck.isnan()
        n = valid.sum()
        eta = ck.neg().relu().where(valid, 0.0)
        metrics[f"{prefix}-{k}"] = (eta > 0).sum() / n
        metrics[f"{prefix}-{k}-mean"] = eta.sum() / n
        metrics[f"{prefix}-{k}-max"] = eta.max().where(n > 0, float("nan"))
        metrics[f"{prefix}-{k}-min-c"] = _min(ck)
    metrics[f"{prefix}-min-c"] = min_c(c)
    return metrics
