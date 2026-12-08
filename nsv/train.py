"""Shared training helper for problems whose data fits in memory."""

import logging
import math
import time
from collections.abc import Callable, Sequence
from functools import partial
from itertools import chain

import torch
from tensordict import TensorDict
from torch import Tensor
from torch.nn import Module
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR, LRScheduler

from nsv.method import EpochContext, Method

log = logging.getLogger(__name__)


def param_groups(model: Module, method: Method) -> list[dict]:
    """Primal parameter groups: the model at the optimizer's learning rate, then the method's groups."""
    return [{"params": list(model.parameters()), "name": "model"}, *method.param_groups()]


def cosine_from(optimizer: Optimizer, num_epochs: int, start: int, factor: float) -> LRScheduler:
    """Constant learning rate before epoch ``start``, then cosine decay of every parameter group to
    ``factor`` times its own initial learning rate at ``num_epochs``.

    The floor is relative so that groups at different learning rates (``slack_lr``) keep their ratio.
    """
    decay = max(num_epochs - start, 1)

    def scale(epoch: int) -> float:
        progress = min(max(epoch - start, 0) / decay, 1.0)
        return factor + (1.0 - factor) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, scale)


def _clipped(params: list[Tensor], max_norm: float) -> dict:
    """Clip the gradients of ``params`` to norm ``max_norm``; returns the norm before clipping, after
    clipping and the factor that ``clip_grad_norm_`` applied."""
    raw = torch.nn.utils.clip_grad_norm_(params, max_norm)
    scale = (max_norm / (raw + 1e-6)).clamp(max=1.0)
    return {"grad-clip-global-raw": raw, "grad-clip-global-applied": raw * scale, "grad-clip-global-scale": scale}


def reduce_epoch(records: list[dict]) -> dict[str, float]:
    """Reduce per batch metrics over an epoch: minimum for ``*min-c`` and ``*-min-s``, maximum for ``*-max``, mean otherwise."""
    out = {}
    for k in records[0]:
        values = torch.stack([torch.as_tensor(r[k], dtype=torch.float32) for r in records])
        if k.endswith(("min-c", "-min-s")):
            out[k] = float(values.min())
        elif k.endswith("-max"):
            out[k] = float(values.max())
        else:
            out[k] = float(values.mean())
    return out


def train(
    model: Module,
    method: Method,
    problem,
    loader: list[TensorDict],
    optimizer: Optimizer,
    generator: torch.Generator | None,
    num_epochs: int,
    eval_every: int,
    log_every: int,
    metrics_every: int = 1,
    tail_epochs: int = 0,
    lr_scheduler: LRScheduler | None = None,
    clip_grad_norm: float | None = None,
    callbacks: Sequence[Callable[[int, Module], dict]] = (),
) -> list[dict]:
    """Train ``model`` with ``method`` and return the logged metric rows.

    Parameters
    ----------
    model : Module
        Primary network.
    method : Method
        Constraint method.
    problem : object
        Problem; ``problem.points(generator)`` is attached to every batch and
        ``problem.metrics(model)`` evaluated every ``eval_every`` epochs and every epoch of the last ``tail_epochs``.
    loader : list[TensorDict]
        Data batches of one epoch.
    optimizer : Optimizer
        Primal optimizer; its parameter groups are the parameters of the backward pass.
    generator : torch.Generator | None
        ``None`` keeps the canonical points; a generator resamples them for every batch.
    num_epochs : int
        Number of epochs.
    eval_every, log_every : int
        Evaluation and logging cadence in epochs.
    metrics_every : int, optional
        Rows of epochs that are multiples of ``metrics_every`` and the last epoch are returned (default: ``1``).
    tail_epochs : int, optional
        The last ``tail_epochs`` epochs are evaluated and their rows returned, whatever ``eval_every`` and
        ``metrics_every`` (default: ``0``, the last epoch only).
    lr_scheduler : LRScheduler | None, optional
        Stepped once per epoch (default: ``None``, a constant learning rate).
    clip_grad_norm : float | None, optional
        Gradient norm cap on all primal parameters together (default: ``None``, no clipping, and the
        global norm ``grad-norm`` is logged).
    callbacks : Sequence[Callable[[int, Module], dict]], optional
        Called after every epoch, in order; their entries join the row (default: none).

    Returns
    -------
    list[dict]
        Metric rows with the weighted loss terms, ``total``, the method diagnostics, the ``train-*``
        violation statistics of the step's constraint profile (methods that evaluate one), the
        gradient norms, the learning rates (``lr`` of the model, ``lr-<name>`` of every group),
        the evaluation metrics where evaluated, and the wall time since the start of training (``time``).
    """
    groups = optimizer.param_groups
    params = list(chain(*(g["params"] for g in groups)))
    grad_norm = (lambda: {"grad-norm": torch.nn.utils.clip_grad_norm_(params, math.inf)}) if clip_grad_norm is None else partial(_clipped, params, clip_grad_norm)

    def batches():
        for batch in loader:
            yield batch.copy().set("points", problem.points(generator))

    rows = []
    start = time.perf_counter()
    for epoch in range(num_epochs):
        row = {"epoch": epoch} | method.on_epoch_start(model, EpochContext(epoch, batches))
        records = []
        for batch in batches():
            terms, metrics = method.loss(model, batch)
            metrics |= method.train_violations
            total = sum(terms.values())
            optimizer.zero_grad()
            total.backward(inputs=params)
            metrics |= grad_norm()
            optimizer.step()
            records.append({k: v.detach() for k, v in terms.items()} | {"total": total.detach()} | metrics)
        epoch_metrics = reduce_epoch(records)
        row |= epoch_metrics | {"lr": groups[0]["lr"]} | {f"lr-{g['name']}": g["lr"] for g in groups}
        row |= method.on_epoch_end(model, EpochContext(epoch, batches))
        if lr_scheduler is not None:
            lr_scheduler.step()
        last = epoch == num_epochs - 1
        if epoch % eval_every == 0 or epoch >= num_epochs - tail_epochs or last:
            row |= problem.metrics(model)
        for callback in callbacks:
            row |= callback(epoch, model)
        row = {k: float(v) for k, v in row.items()}
        row["time"] = time.perf_counter() - start
        if epoch % log_every == 0 or last:
            log.info("Epoch %s: %s", epoch, ", ".join(f"{k}: {v:.4g}" for k, v in row.items() if k != "epoch"))
        if epoch % metrics_every == 0 or epoch >= num_epochs - tail_epochs or last:
            rows.append(row)
    return rows
