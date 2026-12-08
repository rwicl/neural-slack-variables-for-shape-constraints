"""Calibration of fresh latent codes of a frozen volatility autodecoder to held out surfaces."""

from collections.abc import Callable
from pathlib import Path

import pandas as pd
import torch
from tensordict import TensorDict
from torch.nn import Parameter

from experiments.vol_autodec.data import Collator, build_datasets
from experiments.vol_autodec.evaluate import surface_statistics, with_grid
from experiments.vol_autodec.load import load_run
from experiments.vol_autodec.model import AutoDecoder
from experiments.vol_autodec.problem import VolProblem
from nsv.method import Method


Parametrization = tuple[Callable[[], torch.Tensor], torch.optim.Optimizer, Callable[[], torch.Tensor]]


def whitened_codes(
    model: AutoDecoder,
    batch: TensorDict,
    kl_weight: float,
    weight_scale: float,
    max_iter: int = 20,
    tolerance_grad: float = 1e-7,
    tolerance_change: float = 1e-9,
    history_size: int = 100,
) -> Parametrization:
    """GP-whitened codes optimized by unbounded L-BFGS with a strong Wolfe line search, penalized by the GP
    negative log prior ``0.5 |w|^2`` with weight ``weight_scale * kl_weight / S`` for ``S`` slices.

    ``weight_scale = 1`` weights the prior as the training objective does, whose KL to the prior has weight
    ``kl_weight`` per slice, so that the calibration is a MAP estimate under the trained model."""
    whitened = Parameter(batch["slice_times"].new_zeros(1, batch["slice_times"].shape[-2], model.latent_channels))
    weight = weight_scale * kl_weight / int(batch["slice_times"].isfinite().sum())
    optimizer = torch.optim.LBFGS(
        [whitened], lr=1.0, max_iter=max_iter, tolerance_grad=tolerance_grad, tolerance_change=tolerance_change,
        history_size=history_size, line_search_fn="strong_wolfe",
    )
    return lambda: model.gp_prior.unwhiten(whitened, batch["slice_times"]), optimizer, lambda: weight * 0.5 * whitened.square().sum()


def calibrate(
    model: AutoDecoder,
    problem: VolProblem,
    batch: TensorDict,
    kl_weight: float,
    steps: int,
    num_points: int,
    k_range: tuple[float, float],
    **kwargs,
) -> tuple[pd.DataFrame, torch.Tensor]:
    """Fit the slice codes of one surface to its quotes by ``steps`` optimizer steps on ``problem.error`` plus the
    penalty of the parametrization.

    Parameters
    ----------
    model : AutoDecoder
        Frozen model.
    problem : VolProblem
        Reconstruction error and constraints.
    batch : TensorDict
        One surface; ``batch["params"]`` is left at the slice parameters of the final step.
    kl_weight : float
        Weight of the KL term per slice in the model's training objective.
    steps : int
        Optimizer steps.
    num_points, k_range
        Evaluation grid of the constraints.

    Other Parameters
    ----------------
    weight_scale, max_iter, tolerance_grad, tolerance_change, history_size
        Options of :func:`whitened_codes`.

    Returns
    -------
    pd.DataFrame
        One row per step (step 0 is the start): the reconstruction loss ``loss``, without the penalty, and
        :func:`~experiments.vol_autodec.evaluate.surface_statistics` on the evaluation grid. The constraints
        are not part of the objective, and the codes start at the prior mean.
    Tensor
        Final codes ``[S, D]`` of the ``S`` listed expiries, in increasing expiry.
    """
    codes, step_optimizer, penalty = whitened_codes(model, batch, kl_weight, **kwargs)

    def closure():
        step_optimizer.zero_grad()
        loss = problem.error(model, batch.set("params", model.transformer(codes(), batch["slice_times"]))) + penalty()
        loss.backward()
        return loss

    def record(step: int) -> dict:
        with torch.no_grad():
            batch["params"] = model.transformer(codes(), batch["slice_times"])
            loss = problem.error(model, batch)
        stats = surface_statistics(problem.constraints(model, with_grid(batch, num_points, k_range)))
        return {"step": step, "loss": loss.item()} | {k: v.item() for k, v in stats.items()}

    rows = [record(0)]
    for step in range(1, steps + 1):
        step_optimizer.step(closure)
        rows.append(record(step))
    valid = batch["slice_times"][0, :, 0].isfinite()
    return pd.DataFrame(rows), codes().detach()[0, valid]


def calibrate_run(
    run_dir: Path,
    spread_beta: float,
    datasets: dict,
    domain: dict,
    steps: int,
    num_points: int,
    k_range: list[float],
    weight_scale: float,
) -> pd.DataFrame:
    """Calibrate a finished run to every surface of ``datasets``, and write the steps to ``run_dir/calibration.csv``
    and the final codes of :func:`calibrate` to ``run_dir/calibration_codes.pt``, as ``{dataset: {sample id: codes}}``.

    Runs on the CPU in double precision, with the band distance of the loss smoothed by ``spread_beta``
    for the line search. ``datasets`` and ``domain`` are specs as in the run config; the surfaces are not reflected.
    """
    cfg, _, problem, model, _ = load_run(run_dir, ["device=cpu", f"spread_beta={spread_beta}"])
    model.requires_grad_(False).double()
    collator = Collator(cfg.model.max_slices, cfg.k_bucket)
    frames, codes = [], {}
    for name, dataset in build_datasets(cfg.data_dir, datasets, **domain, reflect=False).items():
        codes[name] = {}
        for index in range(len(dataset)):
            batch = collator([(dataset[index], 0, index)]).apply(lambda v: v.double() if v.is_floating_point() else v)
            frame, codes[name][index] = calibrate(model, problem, batch, cfg.beta, steps, num_points, tuple(k_range), weight_scale=weight_scale)
            frames.append(frame.assign(dataset=name, sample_id=index))
    rows = pd.concat(frames, ignore_index=True)
    rows.to_csv(run_dir / "calibration.csv", index=False)
    torch.save(codes, run_dir / "calibration_codes.pt")
    return rows


def calibrated_surface(run_dir: Path, name: str, index: int, datasets: dict, domain: dict) -> tuple[AutoDecoder, VolProblem, Method, TensorDict]:
    """Surface ``index`` of dataset ``name`` with the codes :func:`calibrate_run` saved for it, without calibrating.

    Returns the model, problem and method (its slack or multiplier network) in double precision, and the
    surface's batch with its calibrated ``params``. ``datasets`` and ``domain`` must be those of the calibration.
    """
    cfg, _, problem, model, method = load_run(run_dir, ["device=cpu"])
    model.requires_grad_(False).double()
    for key in ("slack_net", "multiplier_net"):
        if hasattr(method, key):
            getattr(method, key).requires_grad_(False).double()
    dataset = build_datasets(cfg.data_dir, {name: datasets[name]}, **domain, reflect=False)[name]
    batch = Collator(cfg.model.max_slices, cfg.k_bucket)([(dataset[index], 0, index)]).apply(lambda v: v.double() if v.is_floating_point() else v)
    valid = batch["slice_times"][0, :, 0].isfinite()
    latent = batch["slice_times"].new_zeros(1, valid.shape[0], model.latent_channels)
    latent[0, valid] = torch.load(run_dir / "calibration_codes.pt")[name][index]
    with torch.no_grad():
        batch["params"] = model.transformer(latent, batch["slice_times"])
    return model, problem, method, batch
