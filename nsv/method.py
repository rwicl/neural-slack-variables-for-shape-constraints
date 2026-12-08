"""Constraint enforcement methods on top of :mod:`nsv.functional`.

A method turns a problem's constraint profile into loss terms.
A problem is duck typed: ``error(model, batch)``, ``constraints(model, batch)``,
``evaluate(net, batch)``, ``points(generator)``, ``reduce(values, is_valid)``.
Constraint profiles are TensorDicts keyed by constraint name, NaN where a constraint is undefined.
"""

import copy
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import torch
from tensordict import TensorDict
from torch import Tensor
from torch.nn import Module, Parameter

from nsv.functional import alm_phr, ema_step, hinge, lagrangian, slack_loss, slack_residual
from nsv.ramp import weight
from nsv.violations import violations


@dataclass(frozen=True)
class EpochContext:
    epoch: int
    batches: Callable[[], Iterable[TensorDict]]


def _valid(ck: Tensor, eps: float) -> tuple[Tensor, Tensor]:
    """Replace undefined (NaN) constraint values by ``eps`` and return them with the validity mask."""
    is_valid = ~ck.isnan()
    return torch.where(is_valid, ck, eps), is_valid


class Method:
    """Base class and the baseline: data loss only, no jointly trained parameters, empty epoch hooks.

    Subclasses override ``loss(model, batch) -> (terms, metrics)`` with weighted ``terms``.
    ``loss`` may advance per step state (multipliers, EMA targets, weight observations),
    so it is called once per optimizer step.
    """

    train_violations: dict[str, Tensor] = {}

    def __init__(self, problem):
        self.problem = problem

    def constraints(self, model: Module, batch: TensorDict) -> TensorDict:
        """The constraint profile of an optimizer step's batch; records its ``train-*`` violation statistics.

        Evaluations outside the optimizer step (dual and fitting phases) call ``problem.constraints``.
        """
        c = self.problem.constraints(model, batch)
        self.train_violations = violations(c, "train")
        return c

    @classmethod
    def build(cls, model: Module, problem, **kwargs) -> "Method":
        """Build from config options; methods with state shaped like the constraint profile override this."""
        return cls(problem, **kwargs)

    def loss(self, model: Module, batch: TensorDict) -> tuple[dict[str, Tensor], dict]:
        """The data term only."""
        return {"data": self.problem.error(model, batch)}, {}

    def param_groups(self) -> list[dict]:
        """Primal optimizer parameter groups of the jointly trained networks, each with its own ``lr``."""
        return []

    def on_epoch_start(self, model: Module, ctx: EpochContext) -> dict:
        return {}

    def on_epoch_end(self, model: Module, ctx: EpochContext) -> dict:
        return {}


class Penalty(Method):
    """Hinge penalty ``rho reduce(relu(eps - c)^p / p)``."""

    def __init__(self, problem, eps: dict[str, float], rho, p: float):
        self.problem = problem
        self.eps = eps
        self.rho = rho
        self.p = p

    def loss(self, model, batch):
        terms = {"data": self.problem.error(model, batch)}
        c = self.constraints(model, batch)
        self.rho.observe(c)
        for k, eps in self.eps.items():
            ck, is_valid = _valid(c[k], eps)
            terms[f"hinge-{k}"] = self.rho.value * self.problem.reduce(hinge(ck, eps, self.p), is_valid)
        return terms, {"rho": self.rho.value}

    def on_epoch_end(self, model, ctx):
        self.rho.step(ctx.epoch)
        return {}


class NSV(Method):
    """Neural slack variable ``s = eps + slack_net`` trained jointly with the model.

    The slack loss is ``rho reduce(|R(c, s)|^p / p)``; the order one Sobolev slack loss adds
    ``rho sobolev_weight (d / m) mean(|J_x r^T v|^2 / 2)`` for a Rademacher probe ``v`` with
    ``d`` the point dimension and ``m`` the valid constraint channels per point; invalid cells are
    excluded from the probe.
    ``slack-{k}-min-s`` logs the minimum of ``slack_net`` (without ``eps``) on the batch's points, before the step.
    The probe estimate needs a separate point per output location: with points shared across
    outputs the pullback sums over those outputs.

    Parameters
    ----------
    problem : object
        Problem.
    slack_net : Module
        Positive network; ``problem.evaluate(slack_net, batch)`` reads it as a profile.
    eps : dict[str, float]
        Margin per constraint key.
    rho : Constant | Plateau
        Slack loss weight.
    transform, softness, p :
        Slack loss, see :func:`nsv.functional.slack_loss`.
    slack_lr : float
        Learning rate of the slack network in the primal optimizer.
    sobolev_weight : float | None, optional
        Weight of the order one term relative to the value term; ``None`` skips the term and the
        point gradients it needs, ``0.0`` computes and logs it without training on it (default: ``None``).
    """

    def __init__(self, problem, slack_net, eps, rho, transform, softness, p, slack_lr, sobolev_weight=None):
        self.problem = problem
        self.slack_net = slack_net
        self.eps = eps
        self.rho = rho
        self.transform = transform
        self.softness = softness
        self.p = p
        self.sobolev_weight = sobolev_weight
        self.slack_lr = slack_lr

    def param_groups(self):
        return [{"params": list(self.slack_net.parameters()), "lr": self.slack_lr, "name": "slack"}]

    def loss(self, model, batch):
        terms = {"data": self.problem.error(model, batch)}
        if self.sobolev_weight is not None:
            points = batch["points"].apply(torch.Tensor.requires_grad_)
        c = self.constraints(model, batch)
        self.rho.observe(c)
        s = self.problem.evaluate(self.slack_net, batch)
        metrics = {}
        for k, eps in self.eps.items():
            ck, is_valid = _valid(c[k], eps)
            r = slack_residual(ck, eps + s[k], self.transform, self.softness)
            value = self.problem.reduce(r.abs().pow(self.p) / self.p, is_valid)
            metrics[f"slack-{k}"] = value.detach()
            metrics[f"slack-{k}-min-s"] = s[k].detach().where(is_valid, float("inf")).min()
            if self.sobolev_weight is not None:
                probe = torch.empty_like(r).bernoulli_(0.5).mul_(2.0).sub_(1.0).mul_(is_valid)
                dr, = torch.autograd.grad(r, points[k], grad_outputs=probe, create_graph=True)
                scale = points[k].shape[-1] * points[k][..., 0].numel() / is_valid.sum()
                first = scale * (dr.square() / 2).mean()
                metrics[f"slack-{k}-order1"] = first.detach()
                value = value + self.sobolev_weight * first
            terms[f"nsv-{k}"] = self.rho.value * value
        return terms, metrics | {"rho": self.rho.value}

    def on_epoch_end(self, model, ctx):
        self.rho.step(ctx.epoch)
        return {}


def _dense_zeros(model, problem, eps) -> dict[str, Tensor]:
    """Zeros shaped like the constraint profile on the canonical points."""
    c = problem.constraints(model, TensorDict({"points": problem.points(None)}))
    return {k: torch.zeros_like(c[k].detach()) for k in eps}


class PointwiseEMA(Method):
    """Pointwise EMA target ``s <- lerp(s, max(c, eps), 1 - 2^(-1/h))`` in place of the neural slack.

    ``s`` is updated from the detached current profile before the slack loss is formed.
    Half life ``h = 0`` gives the projected target, ``h = inf`` a fixed target.
    Requires fixed, full batch points.
    """

    def __init__(self, problem, target, eps, rho, half_life, transform, softness, p):
        self.problem = problem
        self.target = target
        self.eps = eps
        self.rho = rho
        self.rate = 1.0 if half_life == 0 else 1 - 2 ** (-1 / half_life)
        self.transform = transform
        self.softness = softness
        self.p = p

    @classmethod
    def build(cls, model, problem, eps, margin_init, **kwargs):
        """Initialize the target at ``eps + margin_init`` on the canonical points."""
        target = {k: z + margin_init + eps[k] for k, z in _dense_zeros(model, problem, eps).items()}
        return cls(problem, target, eps, **kwargs)

    def loss(self, model, batch):
        terms = {"data": self.problem.error(model, batch)}
        c = self.constraints(model, batch)
        self.rho.observe(c)
        metrics = {}
        for k, eps in self.eps.items():
            ck, is_valid = _valid(c[k], eps)
            self.target[k] = ema_step(self.target[k], ck.detach(), eps, self.rate)
            value = self.problem.reduce(slack_loss(ck, self.target[k], self.transform, self.softness, self.p), is_valid)
            metrics[f"slack-{k}"] = value.detach()
            terms[f"ema-{k}"] = self.rho.value * value
        return terms, metrics | {"rho": self.rho.value}

    def on_epoch_end(self, model, ctx):
        self.rho.step(ctx.epoch)
        return {}


class Lagrangian(Method):
    """Dense multipliers with a projected dual step before the primal step.

    ``lam <- relu(lam + dual_step (eps - c))``, then the term ``reduce(lam (eps - c))``
    with the updated, detached ``lam``. The dual gradient is not divided by the number of points.
    Requires fixed, full batch points.
    """

    def __init__(self, problem, lam, eps, dual_opt):
        self.problem = problem
        self.lam = lam
        self.eps = eps
        self.dual_opt = dual_opt

    @classmethod
    def build(cls, model, problem, eps, dual_step):
        """Zero multipliers on the canonical points and their dual optimizer.

        Parameters
        ----------
        dual_step : float
            Ascent step (the learning rate of the dual optimizer).
        """
        lam = {k: Parameter(z) for k, z in _dense_zeros(model, problem, eps).items()}
        dual_opt = torch.optim.SGD(list(lam.values()), lr=dual_step, maximize=True)
        return cls(problem, lam, eps, dual_opt)

    def loss(self, model, batch):
        terms = {"data": self.problem.error(model, batch)}
        c = self.constraints(model, batch)
        valid = {k: _valid(c[k], eps) for k, eps in self.eps.items()}
        for k, eps in self.eps.items():
            self.lam[k].grad = (eps - valid[k][0]).detach()
        self.dual_opt.step()
        metrics = {}
        for k, eps in self.eps.items():
            lam = self.lam[k].data.relu_()
            ck, is_valid = valid[k]
            terms[f"lagrangian-{k}"] = self.problem.reduce(lagrangian(lam, ck, eps), is_valid)
            metrics |= {f"lam-{k}-mean": self.problem.reduce(lam, is_valid), f"lam-{k}-max": lam.max(), f"lam-{k}-nnz-frac": self.problem.reduce((lam > 0).float(), is_valid)}
        return terms, metrics


class ALM(Method):
    """Dense multipliers in the PHR augmented Lagrangian.

    ``lam <- relu(lam + alpha (eps - c))`` with ``alpha = dual_step``, or ``alpha = rho`` when
    ``dual_step`` is ``None``, then the term ``reduce(alm_phr(lam, c, eps, rho))`` with the updated ``lam``.
    Requires fixed, full batch points.
    """

    def __init__(self, problem, lam, eps, rho, dual_step):
        self.problem = problem
        self.lam = lam
        self.eps = eps
        self.rho = rho
        self.dual_step = dual_step

    @classmethod
    def build(cls, model, problem, eps, **kwargs):
        """Zero multipliers on the canonical points."""
        return cls(problem, _dense_zeros(model, problem, eps), eps, **kwargs)

    def loss(self, model, batch):
        terms = {"data": self.problem.error(model, batch)}
        c = self.constraints(model, batch)
        self.rho.observe(c)
        rho = self.rho.value
        alpha = rho if self.dual_step is None else self.dual_step
        metrics = {}
        for k, eps in self.eps.items():
            ck, is_valid = _valid(c[k], eps)
            self.lam[k] = (self.lam[k] + alpha * (eps - ck.detach())).relu()
            terms[f"alm-{k}"] = self.problem.reduce(alm_phr(self.lam[k], ck, eps, rho), is_valid)
            metrics |= {f"lam-{k}-mean": self.problem.reduce(self.lam[k], is_valid), f"lam-{k}-max": self.lam[k].max(), f"lam-{k}-nnz-frac": self.problem.reduce((self.lam[k] > 0).float(), is_valid)}
        return terms, metrics | {"rho": rho}

    def on_epoch_end(self, model, ctx):
        self.rho.step(ctx.epoch)
        return {}


MULTIPLIER_ACTIVATIONS = {"abs": torch.abs, "relu": torch.relu}


class JointNeuralALM(Method):
    """Multiplier network trained jointly with the model by gradient routing.

    The terms are ``reduce(alm_phr(lam.detach(), c))`` for the model and
    ``-dual_scale reduce(alm_phr(lam, c.detach()))`` for the multiplier network,
    ``lam = activation(multiplier_net)`` evaluated on the detached batch.
    """

    def __init__(self, problem, multiplier_net, eps, rho, dual_scale, multiplier_activation, multiplier_lr):
        self.problem = problem
        self.multiplier_net = multiplier_net
        self.eps = eps
        self.rho = rho
        self.dual_scale = dual_scale
        self.multiplier_activation = multiplier_activation
        self.multiplier_lr = multiplier_lr

    def param_groups(self):
        return [{"params": list(self.multiplier_net.parameters()), "lr": self.multiplier_lr, "name": "multiplier"}]

    def loss(self, model, batch):
        terms = {"data": self.problem.error(model, batch)}
        c = self.constraints(model, batch)
        self.rho.observe(c)
        lam = self.problem.evaluate(self.multiplier_net, batch.detach())
        rho = self.rho.value
        metrics = {}
        for k, eps in self.eps.items():
            ck, is_valid = _valid(c[k], eps)
            lam_k = MULTIPLIER_ACTIVATIONS[self.multiplier_activation](lam[k])
            terms[f"alm-{k}"] = self.problem.reduce(alm_phr(lam_k.detach(), ck, eps, rho), is_valid)
            terms[f"alm-dual-{k}"] = -self.dual_scale * self.problem.reduce(
                alm_phr(lam_k, ck.detach(), eps, rho), is_valid
            )
            metrics[f"lam-{k}-mean"] = self.problem.reduce(lam_k.detach(), is_valid)
        return terms, metrics | {"rho": rho}

    def on_epoch_end(self, model, ctx):
        self.rho.step(ctx.epoch)
        return {}


def _clipped_step(optimizer, params, loss: Tensor, clip_grad_norm: float) -> None:
    optimizer.zero_grad()
    loss.backward(inputs=params)
    torch.nn.utils.clip_grad_norm_(params, clip_grad_norm)
    optimizer.step()


class PDLNeuralALM(Method):
    """Phased primal-dual learning (Park and Van Hentenryck, 2023) with the PHR augmented Lagrangian.

    Primal steps use ``lam = relu(multiplier_net)`` detached. After every ``dual_phase_every``
    epochs, a dual phase runs ``dual_phase_epochs`` passes over ``ctx.batches`` regressing the
    multiplier network on ``relu(snapshot + alpha (eps - c))`` for a frozen snapshot taken at the
    start of the phase, ``alpha = dual_step`` or ``rho`` when ``dual_step`` is ``None``.
    The multiplier network has its own Adam optimizer with learning rate ``multiplier_lr``.
    """

    def __init__(self, problem, multiplier_net, eps, rho, dual_step, multiplier_lr, dual_phase_every, dual_phase_epochs, clip_grad_norm):
        self.problem = problem
        self.multiplier_net = multiplier_net
        self.eps = eps
        self.rho = rho
        self.dual_step = dual_step
        self.dual_opt = torch.optim.Adam(multiplier_net.parameters(), lr=multiplier_lr)
        self.dual_phase_every = dual_phase_every
        self.dual_phase_epochs = dual_phase_epochs
        self.clip_grad_norm = clip_grad_norm

    def loss(self, model, batch):
        terms = {"data": self.problem.error(model, batch)}
        c = self.constraints(model, batch)
        self.rho.observe(c)
        with torch.no_grad():
            lam = self.problem.evaluate(self.multiplier_net, batch.detach()).apply(torch.relu)
        rho = self.rho.value
        for k, eps in self.eps.items():
            ck, is_valid = _valid(c[k], eps)
            terms[f"alm-{k}"] = self.problem.reduce(alm_phr(lam[k], ck, eps, rho), is_valid)
        return terms, {"rho": rho}

    def on_epoch_end(self, model, ctx):
        if (ctx.epoch + 1) % self.dual_phase_every != 0:
            self.rho.step(ctx.epoch)
            return {}
        snapshot = copy.deepcopy(self.multiplier_net).requires_grad_(False)
        alpha = self.rho.value if self.dual_step is None else self.dual_step
        params = list(self.multiplier_net.parameters())
        for _ in range(self.dual_phase_epochs):
            residuals = []
            for batch in ctx.batches():
                batch = batch.detach()
                with torch.no_grad():
                    c = self.problem.constraints(model, batch)
                    old = self.problem.evaluate(snapshot, batch)
                lam = self.problem.evaluate(self.multiplier_net, batch)
                loss = 0.0
                residual = {}
                for k, eps in self.eps.items():
                    ck, is_valid = _valid(c[k], eps)
                    target = (old[k] + alpha * (eps - ck)).relu()
                    mse = self.problem.reduce((lam[k] - target).square(), is_valid)
                    residual[k] = mse.detach()
                    loss = loss + mse
                _clipped_step(self.dual_opt, params, loss, self.clip_grad_norm)
                residuals.append(residual)
        self.rho.step(ctx.epoch)
        return {f"dual-mse-{k}": torch.stack([r[k] for r in residuals]).mean() for k in self.eps}


class NeuralEMA(Method):
    """EMA target fitted into a positive network in phases, in place of a jointly trained slack.

    The slack loss uses ``s = eps + slack_net`` detached. Every ``target_phase_every`` epochs,
    at epoch start, ``target_phase_epochs`` passes over ``ctx.batches`` regress ``s`` on
    ``lerp(s_snapshot, max(c, eps), 1 - 2^(-1/h))`` with a frozen snapshot taken at the start of
    the phase, by squared error, or by the slack loss (``transform``, ``softness``, ``p``) with
    ``fit_transform``. The target network has its own Adam optimizer with learning rate ``target_lr``.
    """

    def __init__(self, problem, slack_net, eps, rho, half_life, transform, softness, p, target_lr, target_phase_every, target_phase_epochs, clip_grad_norm, fit_transform=False):
        self.problem = problem
        self.slack_net = slack_net
        self.eps = eps
        self.rho = rho
        self.rate = 1.0 if half_life == 0 else 1 - 2 ** (-1 / half_life)
        self.transform = transform
        self.softness = softness
        self.p = p
        self.target_opt = torch.optim.Adam(slack_net.parameters(), lr=target_lr)
        self.target_phase_every = target_phase_every
        self.target_phase_epochs = target_phase_epochs
        self.clip_grad_norm = clip_grad_norm
        self.fit_transform = fit_transform

    def loss(self, model, batch):
        terms = {"data": self.problem.error(model, batch)}
        c = self.constraints(model, batch)
        self.rho.observe(c)
        with torch.no_grad():
            s = self.problem.evaluate(self.slack_net, batch.detach())
        metrics = {}
        for k, eps in self.eps.items():
            ck, is_valid = _valid(c[k], eps)
            value = self.problem.reduce(slack_loss(ck, eps + s[k], self.transform, self.softness, self.p), is_valid)
            metrics[f"slack-{k}"] = value.detach()
            terms[f"ema-{k}"] = self.rho.value * value
        return terms, metrics | {"rho": self.rho.value}

    def on_epoch_start(self, model, ctx):
        if ctx.epoch % self.target_phase_every != 0:
            return {}
        snapshot = copy.deepcopy(self.slack_net).requires_grad_(False)
        params = list(self.slack_net.parameters())
        for _ in range(self.target_phase_epochs):
            residuals = []
            for batch in ctx.batches():
                batch = batch.detach()
                with torch.no_grad():
                    c = self.problem.constraints(model, batch)
                    old = self.problem.evaluate(snapshot, batch)
                s = self.problem.evaluate(self.slack_net, batch)
                loss = 0.0
                residual = {}
                for k, eps in self.eps.items():
                    ck, is_valid = _valid(c[k], eps)
                    target = ema_step(eps + old[k], ck, eps, self.rate)
                    if self.fit_transform:
                        fit = slack_loss(target, eps + s[k], self.transform, self.softness, self.p)
                    else:
                        fit = (eps + s[k] - target).square()
                    fit = self.problem.reduce(fit, is_valid)
                    residual[k] = fit.detach()
                    loss = loss + fit
                _clipped_step(self.target_opt, params, loss, self.clip_grad_norm)
                residuals.append(residual)
        return {f"target-fit-{k}": torch.stack([r[k] for r in residuals]).mean() for k in self.eps}

    def on_epoch_end(self, model, ctx):
        self.rho.step(ctx.epoch)
        return {}


METHODS = {
    "baseline": Method,
    "pen": Penalty,
    "nsv": NSV,
    "ema": PointwiseEMA,
    "lag": Lagrangian,
    "alm": ALM,
    "joint-neural-alm": JointNeuralALM,
    "pdl-neural-alm": PDLNeuralALM,
    "neural-ema": NeuralEMA,
}


def build_method(model: Module, problem, name: str, **kwargs) -> Method:
    """Build the method ``name`` from its config options.

    A ``rho`` spec becomes a weight (see :func:`weight`). Auxiliary networks built by the experiment
    are passed as ``slack_net`` or ``multiplier_net``. Options the method does not take raise ``TypeError``.
    """
    if "rho" in kwargs:
        kwargs["rho"] = weight(kwargs["rho"])
    return METHODS[name].build(model, problem, **kwargs)
