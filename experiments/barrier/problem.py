"""Barrier certificate for the polynomial system Barr3 of FOSSIL.

Dynamics ``x' = y``, ``y' = -x - y + x^3 / 3`` on the domain ``XD = [-3, 2.5] x [-2, 1]``.
A certificate ``h`` with safe set ``{h >= 0}`` satisfies

    init:    h(x) - mu_i                  >= 0 on the initial set XI
    unsafe: -h(x) - mu_u                  >= 0 on the unsafe set XU
    nagumo:  grad h(x) . f(x) + gamma h(x) >= 0 on XD
"""

import math

import torch
from tensordict import TensorDict
from torch import Tensor
from torch.nn import Module

from nsv.violations import violations

DOMAIN_LO = (-3.0, -2.0)
DOMAIN_HI = (2.5, 1.0)


def initial_region(pad: float):
    return (
        [((1.5, 0.0), 0.5 + pad)],
        [((-1.8 - pad, -0.1 - pad), (-1.2 + pad, 0.1 + pad)), ((-1.4 - pad, -0.5 - pad), (-1.2 + pad, -0.1 - pad))],
    )


def unsafe_region(pad: float):
    return (
        [((-1.0, -1.0), 0.4 + pad)],
        [((0.4 - pad, 0.1 - pad), (0.6 + pad, 0.5 + pad)), ((0.6 + pad, 0.1 - pad), (0.8 + pad, 0.3 + pad))],
    )


def dynamics(x: Tensor) -> Tensor:
    x0, x1 = x.unbind(-1)
    return torch.stack([x1, -x0 - x1 + x0**3 / 3.0], dim=-1)


def sobol_box(n: int, seed: int, lo, hi) -> Tensor:
    u = torch.quasirandom.SobolEngine(2, scramble=True, seed=seed).draw(n)
    return torch.tensor(lo) + u * (torch.tensor(hi) - torch.tensor(lo))


def sobol_region(n: int, seed: int, region) -> Tensor:
    """``n`` scrambled Sobol points uniform on ``region``, whose pieces must be disjoint.

    The first coordinate picks a piece with probability proportional to its area and is rescaled within that
    piece's share; the pair then maps onto the piece (polar with a square root radius for disks), so the map
    from the unit square is measure preserving and needs no rejection.
    """
    disks, rectangles = region
    areas = torch.tensor([math.pi * r**2 for _, r in disks] + [(hx - lx) * (hy - ly) for (lx, ly), (hx, hy) in rectangles], dtype=torch.float64)
    cdf = areas.cumsum(0)
    cdf = torch.cat([torch.zeros(1, dtype=torch.float64), cdf / cdf[-1]])
    u = torch.quasirandom.SobolEngine(2, scramble=True, seed=seed).draw(n, dtype=torch.float64)
    piece = torch.searchsorted(cdf, u[:, 0].contiguous(), right=True) - 1
    s, t = (u[:, 0] - cdf[piece]) / (cdf[piece + 1] - cdf[piece]), u[:, 1]
    x = torch.empty(n, 2, dtype=torch.float64)
    for i, ((cx, cy), r) in enumerate(disks):
        m = piece == i
        rho, phi = r * s[m].sqrt(), 2 * math.pi * t[m]
        x[m] = torch.stack([cx + rho * phi.cos(), cy + rho * phi.sin()], dim=-1)
    for i, ((lx, ly), (hx, hy)) in enumerate(rectangles, len(disks)):
        m = piece == i
        x[m] = torch.stack([lx + s[m] * (hx - lx), ly + t[m] * (hy - ly)], dim=-1)
    return x.float()


def lattice(shape: tuple[int, int], lo, hi) -> Tensor:
    xs = torch.linspace(lo[0], hi[0], shape[0])
    ys = torch.linspace(lo[1], hi[1], shape[1])
    return torch.stack(torch.meshgrid(xs, ys, indexing="ij"), dim=-1)


class BarrierProblem:
    """Barrier certificate learning without data: the loss is the constraint term alone.

    Parameters
    ----------
    gamma : float
        Decay rate in the Nagumo condition.
    margin : dict[str, float]
        ``mu_i``, ``mu_u`` (and ``0`` for ``nagumo``) by constraint key.
    num_samples : int
        Sobol samples of XI and of XU per draw.
    set_pad : float
        Extension of XI and XU for training; evaluation uses the unpadded sets.
    grid_shape : tuple[int, int]
        Nagumo points: a lattice on the padded domain, or as many Sobol points when resampled.
    pad : float
        Extension of the Nagumo domain.
    num_eval_samples : int
        Sobol samples of the unpadded XI and of the unpadded XU for evaluation.
    eval_shape : tuple[int, int]
        Evaluation lattice of the Nagumo condition on XD.
    seed_data : int
        Seed of the fixed XI samples; the fixed XU samples and the XI and XU evaluation samples use
        ``seed_data + 1``, ``+ 2`` and ``+ 3``.

    Notes
    -----
    Points are ``init: [n, 2]``, ``unsafe: [n, 2]`` and ``nagumo: [h, w, 2]``; every constraint has one channel.
    Nets read out by :meth:`evaluate` have three output channels, ``init``, ``unsafe``, ``nagumo``, each
    evaluated on its own points. The model maps ``[..., 2]`` to ``[...]``.
    """

    keys = ("init", "unsafe", "nagumo")

    def __init__(self, gamma, margin, num_samples, set_pad, grid_shape, pad, num_eval_samples, eval_shape, seed_data):
        self.gamma = gamma
        self.margin = margin
        self.num_samples = num_samples
        self.init_region = initial_region(set_pad)
        self.unsafe_region = unsafe_region(set_pad)
        self.safe = sobol_region(num_samples, seed_data, self.init_region)
        self.unsafe = sobol_region(num_samples, seed_data + 1, self.unsafe_region)
        self.grid_shape = tuple(grid_shape)
        self.lo = (DOMAIN_LO[0] - pad, DOMAIN_LO[1] - pad)
        self.hi = (DOMAIN_HI[0] + pad, DOMAIN_HI[1] + pad)
        self.grid = lattice(self.grid_shape, self.lo, self.hi)
        self.eval_points = TensorDict({
            "init": sobol_region(num_eval_samples, seed_data + 2, initial_region(0.0)),
            "unsafe": sobol_region(num_eval_samples, seed_data + 3, unsafe_region(0.0)),
            "nagumo": lattice(tuple(eval_shape), DOMAIN_LO, DOMAIN_HI),
        })
        self.data = TensorDict({})

    def points(self, generator: torch.Generator | None) -> TensorDict:
        """The fixed XI and XU samples and the Nagumo lattice, or fresh Sobol draws of all three when ``generator`` is given."""
        if generator is None:
            return TensorDict({"init": self.safe.detach(), "unsafe": self.unsafe.detach(), "nagumo": self.grid.detach()})
        seed_nagumo, seed_init, seed_unsafe = torch.randint(0, 2**31, (3,), generator=generator).tolist()
        return TensorDict({
            "init": sobol_region(self.num_samples, seed_init, self.init_region),
            "unsafe": sobol_region(self.num_samples, seed_unsafe, self.unsafe_region),
            "nagumo": sobol_box(self.grid_shape[0] * self.grid_shape[1], seed_nagumo, self.lo, self.hi).reshape(*self.grid_shape, 2),
        })

    def error(self, model: Module, batch: TensorDict) -> Tensor:
        return torch.zeros(())

    def constraints(self, model: Module, batch: TensorDict) -> TensorDict:
        x = batch["points", "nagumo"].requires_grad_()
        with torch.enable_grad():
            h = model(x)
            grad_h, = torch.autograd.grad(h, x, grad_outputs=torch.ones_like(h), create_graph=True)
        nagumo = (grad_h * dynamics(x)).sum(-1) + self.gamma * h - self.margin["nagumo"]
        return TensorDict({
            "init": (model(batch["points", "init"]) - self.margin["init"]).unsqueeze(-1),
            "unsafe": (-model(batch["points", "unsafe"]) - self.margin["unsafe"]).unsqueeze(-1),
            "nagumo": nagumo.unsqueeze(-1).clone(),
        })

    def evaluate(self, net: Module, batch: TensorDict) -> TensorDict:
        return TensorDict({k: net(batch["points", k])[..., i : i + 1] for i, k in enumerate(self.keys)})

    def reduce(self, values: Tensor, is_valid: Tensor) -> Tensor:
        return values[is_valid].mean()

    def metrics(self, model: Module) -> dict:
        """Violations and the sign accuracy of ``h`` (``>= 0`` on XI, ``< 0`` on XU) on the evaluation points."""
        with torch.no_grad():
            c = self.constraints(model, TensorDict({"points": self.eval_points.clone()}))
            safe = (model(self.eval_points["init"]) >= 0).float().mean()
            unsafe = (model(self.eval_points["unsafe"]) < 0).float().mean()
        return violations(c, "eval") | {"sign_acc_safe": safe, "sign_acc_unsafe": unsafe, "sign_acc": (safe + unsafe) / 2}
