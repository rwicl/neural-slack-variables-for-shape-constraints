"""Convex regression in ``d`` dimensions: Hessian eigenvalues ``>= 0``."""

import torch
from tensordict import TensorDict
from torch import Tensor
from torch.nn import Module


class Target(Module):
    """Convex target ``eps logsumexp((x a^T + b) / eps) + mu |x|^2 / 2`` with ``a: [K, d]``, ``b: [K]``."""

    def __init__(self, a: Tensor, b: Tensor, mu: float, eps: float):
        super().__init__()
        self.register_buffer("a", a)
        self.register_buffer("b", b)
        self.mu = mu
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        return self.eps * torch.logsumexp((x @ self.a.T + self.b) / self.eps, dim=-1) + self.mu / 2 * x.square().sum(-1)


def target(num_pieces: int, dim: int, mu: float, eps: float, seed: int) -> Target:
    """:class:`Target` with standard normal ``a`` and ``b`` drawn from ``seed``."""
    generator = torch.Generator().manual_seed(seed)
    a = torch.randn(num_pieces, dim, generator=generator)
    b = torch.randn(num_pieces, generator=generator)
    return Target(a, b, mu, eps)


def sobol(n: int, dim: int, seed: int, scale: float) -> Tensor:
    """Scrambled Sobol points in ``[-scale, scale]^dim``."""
    return (2.0 * torch.quasirandom.SobolEngine(dim, scramble=True, seed=seed).draw(n) - 1.0) * scale


def hessian_eigenvalues(model: Module, x: Tensor) -> Tensor:
    """Ascending eigenvalues ``[N, d]`` of the Hessian of ``model: [N, d] -> [N]`` at ``x``.

    ``x`` must require grad; it is not detached, so the eigenvalues stay differentiable in ``x``.
    Summing the outputs gives pointwise derivatives since points do not interact in the model.
    """
    with torch.enable_grad():
        zero = x * 0.0
        gradient, = torch.autograd.grad(model(x).sum() + zero.sum(), x, create_graph=True)
        gradient = gradient + zero
        rows = [torch.autograd.grad(gradient[:, i].sum(), x, create_graph=True)[0] for i in range(x.shape[-1])]
        eigvals = torch.linalg.eigvalsh(torch.stack(rows, dim=-2))
    return eigvals.clone()


class ConvexProblem:
    """Noisy observations of a convex :class:`Target` on ``[-1, 1]^d`` under ``eig >= 0``.

    Parameters
    ----------
    target : Target
        Ground truth.
    num_data_points : int
        Observations at Sobol points drawn from ``seed_data``.
    noise_std : float
        Observation noise, drawn from ``seed_noise``.
    num_points : int
        Constraint points, a Sobol box drawn from ``seed_points`` on ``[-1 - pad, 1 + pad]^d``.
    pad : float
        Extension of the constraint box.
    seed_points : int
        Seed of the canonical constraint points.
    device : str
        Device of the data and the points.

    Notes
    -----
    Points ``[n, d]`` are under the key ``eig``; nets read out by :meth:`evaluate` map them to
    ``[n, 1]``, the smallest Hessian eigenvalue. The model maps ``[N, d]`` to ``[N]``.
    """

    def __init__(self, target, num_data_points, noise_std, seed_data, seed_noise, num_points, pad, seed_points, device):
        self.dim = target.a.shape[1]
        self.device = device
        x = sobol(num_data_points, self.dim, seed_data, 1.0).to(device)
        z = target.to(device)(x)
        generator = torch.Generator(device=device).manual_seed(seed_noise)
        noise = torch.randn(z.shape, generator=generator, device=device) * noise_std
        self.data = TensorDict({"x": x, "z": z + noise})
        self.num_points = num_points
        self.scale = 1.0 + pad
        self.grid = sobol(num_points, self.dim, seed_points, self.scale).to(device)

    def points(self, generator: torch.Generator | None) -> TensorDict:
        if generator is None:
            return TensorDict({"eig": self.grid.detach()})
        seed = int(torch.randint(0, 2**31, (1,), generator=generator))
        return TensorDict({"eig": sobol(self.num_points, self.dim, seed, self.scale).to(self.device)})

    def error(self, model: Module, batch: TensorDict) -> Tensor:
        return (model(batch["x"]) - batch["z"]).square().mean()

    def constraints(self, model: Module, batch: TensorDict) -> TensorDict:
        eigvals = hessian_eigenvalues(model, batch["points", "eig"].requires_grad_())
        return TensorDict({"eig": eigvals[..., :1]})

    def evaluate(self, net: Module, batch: TensorDict) -> TensorDict:
        return TensorDict({"eig": net(batch["points", "eig"])})

    def reduce(self, values: Tensor, is_valid: Tensor) -> Tensor:
        return values[is_valid].mean()

    def metrics(self, model: Module) -> dict:
        with torch.no_grad():
            return {"mae": (model(self.data["x"]) - self.data["z"]).abs().mean()}


def estimate_violations(problem: ConvexProblem, model: Module, num_samples: int, chunk_size: int, seed: int) -> dict:
    """Monte Carlo violation statistics of the constraint profile of ``problem`` on ``[-1, 1]^d``.

    Streams ``num_samples`` scrambled Sobol points in chunks through :meth:`ConvexProblem.constraints`, the
    smallest Hessian eigenvalue; a point violates when it is negative. Returns the violation rate ``eval-eig``,
    the mean shortfall ``relu(-eig)`` and its max (``-mean``, ``-max``) and the minimum ``eval-min-c``.
    """
    engine = torch.quasirandom.SobolEngine(problem.dim, scramble=True, seed=seed)
    violating, total, shortfall, worst, lowest = 0, 0, 0.0, 0.0, float("inf")
    for start in range(0, num_samples, chunk_size):
        x = (2.0 * engine.draw(min(chunk_size, num_samples - start)) - 1.0).to(problem.device)
        eig = problem.constraints(model, TensorDict({"points": {"eig": x}}))["eig"].detach()
        violating += int((eig < 0).any(-1).sum())
        total += eig.shape[0]
        shortfall += float(eig.neg().relu().mean(-1).sum())
        worst = max(worst, float(eig.neg().relu().max()))
        lowest = min(lowest, float(eig.min()))
    return {
        "eval-eig": violating / total,
        "eval-eig-mean": shortfall / total,
        "eval-eig-max": worst,
        "eval-min-c": lowest,
    }
