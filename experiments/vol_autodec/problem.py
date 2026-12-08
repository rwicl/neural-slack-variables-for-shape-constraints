"""Static arbitrage of implied volatility surfaces at the observed expiries."""

from functools import partial

import torch
import torch.nn.functional as F
from tensordict import TensorDict
from torch import Tensor
from torch.nn import Module


def butterfly(t: Tensor, k: Tensor, iv: Tensor, dv_dk: Tensor, dv_dkk: Tensor) -> Tensor:
    """Normalized butterfly indicator (the implied density up to a positive factor), ``>= 0`` without arbitrage."""
    total = iv * t.sqrt()
    d1 = -k / total + total / 2
    d2 = -k / total - total / 2
    return (1 + dv_dk * t.sqrt() * d1) * (1 + dv_dk * t.sqrt() * d2) + dv_dkk * iv * t


def reconstruction_loss(prediction: Tensor, batch: TensorDict, spread_beta: float | None) -> Tensor:
    """Relative mid implied volatility error squared plus the relative distance outside the bid ask band.

    Errors are averaged over the quotes of a slice, then over the slices of a surface, then over surfaces.
    ``prediction`` is NaN where there is no quote. ``spread_beta`` replaces the hinge of the band distance
    by ``softplus`` with that sharpness, which smooths the loss at the quotes; ``None`` keeps the hinge.
    """
    mid, ask, bid = batch["implied_volatility_mid"], batch["implied_volatility_ask"], batch["implied_volatility_bid"]
    is_valid = ~prediction.isnan()
    mid_mask = is_valid & mid.isfinite()
    band_mask = is_valid & ask.isfinite() & bid.isfinite()
    prediction = prediction.nan_to_num(0.0)
    denominator = mid.nan_to_num(0.5).clamp(min=1e-6)
    mid_err = ((prediction - mid.nan_to_num(0.5)).abs() / denominator).square()
    outside = F.relu if spread_beta is None else partial(F.softplus, beta=spread_beta)
    band_err = (outside(prediction - ask.nan_to_num(1.0)) + outside(bid.nan_to_num(0.0) - prediction)) / denominator

    def average(term: Tensor, mask: Tensor) -> Tensor:
        per_slice_count = mask.sum(dim=-2)
        per_slice = torch.where(mask, term, 0.0).sum(dim=-2) / per_slice_count.clamp(min=1)
        slices = (per_slice_count > 0).sum(dim=-1)
        return (per_slice.sum(dim=-1) / slices.clamp(min=1)).sum() / (slices > 0).sum().clamp(min=1)

    return average(mid_err, mid_mask) + average(band_err, band_mask)


class VolProblem:
    """Calendar (``cal``: ``d(sigma^2 t)/dt >= 0``) and butterfly (``str``) constraints of autodecoded surfaces.

    Parameters
    ----------
    num_points : int
        Log-moneyness points per surface.
    k_range : tuple[float, float]
        Log-moneyness interval of the points.
    spread_beta : float | None
        See :func:`reconstruction_loss`.

    Notes
    -----
    The batch has ``batch_size=[B]`` with the slice parameters ``params: [B, S, D]``, the NaN padded
    ``slice_times: [B, S, 1]`` and quotes ``[B, N, S]``. The points are one log-moneyness grid
    ``[B, K]`` per surface, the same tensor under both keys. Constraints are ``[B, K, S, 1]``, NaN on
    padded slices; the calendar condition uses finite differences from ``t = 0`` over the slices.
    Nets read out by :meth:`evaluate` follow the decoder convention ``net(params, t, k)`` with two
    output channels, ``cal`` and ``str``.
    """

    def __init__(self, num_points: int, k_range: tuple[float, float], spread_beta: float | None):
        self.num_points = num_points
        self.k_range = k_range
        self.spread_beta = spread_beta

    def points(self, generator: torch.Generator | None, batch_size: int) -> TensorDict:
        """Linspace grids when ``generator`` is ``None``, independent uniform draws per surface otherwise, on the CPU."""
        lo, hi = self.k_range
        if generator is None:
            k = torch.linspace(lo, hi, self.num_points).expand(batch_size, -1)
        else:
            k = lo + (hi - lo) * torch.rand(batch_size, self.num_points, generator=generator)
        return TensorDict({"cal": k, "str": k}, batch_size=[batch_size])

    def error(self, model: Module, batch: TensorDict) -> Tensor:
        k = batch["log_moneyness"]
        t = batch["slice_times"].squeeze(-1)[:, None]
        valid = ~(k.isnan() | t.isnan())
        prediction = model.decode_nodes(batch["params"][:, None], t.nan_to_num(nan=1.0), k.nan_to_num(nan=0.0))
        return reconstruction_loss(torch.where(valid, prediction, torch.nan), batch, self.spread_beta)

    def _nodes(self, batch: TensorDict) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Parameters ``[B, 1, S, D]``, expiries ``[B, 1, S]``, log-moneyness ``[B, K, S]`` and the valid slices ``[B, 1, S, 1]``."""
        t = batch["slice_times"].squeeze(-1)
        k = batch["points", "cal"][:, :, None].expand(-1, -1, t.shape[-1])
        return batch["params"].nan_to_num(nan=0.0)[:, None], t.nan_to_num(nan=1.0)[:, None], k, ~t.isnan()[:, None, :, None]

    def constraints(self, model: Module, batch: TensorDict) -> TensorDict:
        batch["points", "cal"].requires_grad_()
        with torch.enable_grad():
            params, t, k, is_valid = self._nodes(batch)
            iv = model.decode_nodes(params, t, k)
            dv_dk, = torch.autograd.grad(iv, k, grad_outputs=torch.ones_like(iv), create_graph=True)
            dv_dkk, = torch.autograd.grad(dv_dk, k, grad_outputs=torch.ones_like(dv_dk), create_graph=True)
            total = iv.square() * t
            dt = t.diff(dim=-1, prepend=torch.zeros_like(t[..., :1])).clamp_min(1e-8)
            cal = total.diff(dim=-1, prepend=torch.zeros_like(total[..., :1])) / dt
            strike = butterfly(t, k, iv, dv_dk, dv_dkk)
        nan = torch.tensor(float("nan"), device=cal.device)
        return TensorDict(
            {"cal": torch.where(is_valid, cal.unsqueeze(-1), nan), "str": torch.where(is_valid, strike.unsqueeze(-1), nan)},
            batch_size=batch.batch_size,
        )

    def evaluate(self, net: Module, batch: TensorDict) -> TensorDict:
        params, t, k, _ = self._nodes(batch)
        out = net(params, t, k)
        return TensorDict({"cal": out[..., 0:1], "str": out[..., 1:2]}, batch_size=batch.batch_size)

    def reduce(self, values: Tensor, is_valid: Tensor) -> Tensor:
        """Mean over the valid cells of each surface, then over surfaces."""
        per_surface = torch.where(is_valid, values, 0.0).sum(dim=(1, 2, 3)) / is_valid.sum(dim=(1, 2, 3)).clamp(min=1)
        return per_surface.mean()
