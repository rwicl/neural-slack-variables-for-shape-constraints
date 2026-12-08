"""Monotone regression in one dimension: ``dfdx >= 0``."""

import torch
from tensordict import TensorDict
from torch import Tensor
from torch.nn import Module

from nsv.violations import violations


def target(x: Tensor, inner_slope: float) -> Tensor:
    """Squared piecewise linear target with slopes 3, ``inner_slope`` and 1 on ``[-1, -1/3, 1/3, 1]``.

    The inner segment pivots about ``(0, 2)``; ``inner_slope < 0`` makes the target decrease
    on ``[-1/3, 1/3]``, against the constraint.
    """
    base = torch.where(
        x >= 1 / 3,
        (2 + inner_slope / 3) + (x - 1 / 3),
        torch.where(x >= -1 / 3, 2.0 + inner_slope * x, (2 - inner_slope / 3) + 3.0 * (x + 1 / 3)),
    )
    return base**2.0


class MonotoneProblem:
    """Noisy observations of :func:`target` on ``[-1, 1]`` under the constraint ``dfdx >= 0``.

    Parameters
    ----------
    num_data_points : int
        Observations on a uniform grid of ``[-1, 1]``.
    noise_std : float
        Observation noise.
    inner_slope : float
        See :func:`target`.
    seed_noise : int
        Seed of the observation noise.
    num_points : int
        Constraint points on ``[-1 - pad, 1 + pad]``.
    pad : float
        Extension of the constraint domain beyond the data.
    num_eval_points : int
        Evaluation grid on ``[-1, 1]``.
    device : str
        Device.

    Notes
    -----
    The batch holds ``x``, ``y`` of shape ``[N]`` and ``points['dfdx']`` of shape ``[n, 1]``.
    Nets read out by :meth:`evaluate` map ``[n, 1]`` to ``[n, 1]``; the model maps ``[N]`` to ``[N]``.
    """

    def __init__(self, num_data_points, noise_std, inner_slope, seed_noise, num_points, pad, num_eval_points, device):
        generator = torch.Generator(device=device).manual_seed(seed_noise)
        x = torch.linspace(-1, 1, num_data_points, device=device)
        noise = torch.randn(num_data_points, generator=generator, device=device) * noise_std
        self.data = TensorDict({"x": x, "y": target(x, inner_slope) + noise})
        self.lo, self.hi = -1.0 - pad, 1.0 + pad
        self.num_points = num_points
        self.grid = torch.linspace(self.lo, self.hi, num_points, device=device).unsqueeze(-1)
        self.eval_points = TensorDict({"dfdx": torch.linspace(-1, 1, num_eval_points, device=device).unsqueeze(-1)})

    def points(self, generator: torch.Generator | None) -> TensorDict:
        if generator is None:
            return TensorDict({"dfdx": self.grid.detach()})
        u = torch.rand(self.num_points, 1, generator=generator, device=self.grid.device)
        return TensorDict({"dfdx": self.lo + (self.hi - self.lo) * u})

    def error(self, model: Module, batch: TensorDict) -> Tensor:
        return (model(batch["x"]) - batch["y"]).square().mean()

    def constraints(self, model: Module, batch: TensorDict) -> TensorDict:
        x = batch["points", "dfdx"].requires_grad_()
        with torch.enable_grad():
            f = model(x[..., 0])
            dfdx, = torch.autograd.grad(f, x, grad_outputs=torch.ones_like(f), create_graph=True)
        return TensorDict({"dfdx": dfdx.clone()})

    def evaluate(self, net: Module, batch: TensorDict) -> TensorDict:
        """Read out a net with one output channel as a profile on the ``dfdx`` points."""
        return TensorDict({"dfdx": net(batch["points", "dfdx"])})

    def reduce(self, values: Tensor, is_valid: Tensor) -> Tensor:
        return values[is_valid].mean()

    def metrics(self, model: Module) -> dict:
        with torch.no_grad():
            c = self.constraints(model, TensorDict({"points": self.eval_points.clone()}))
            mae = (model(self.data["x"]) - self.data["y"]).abs().mean()
        return violations(c, "eval") | {"mae": mae}
