"""Minibatch training of the volatility autodecoder."""

import gc
import logging
import time
from pathlib import Path

import pandas as pd
import torch
from tensordict import TensorDict
from torch.utils.data import DataLoader, Dataset

from experiments.vol_autodec.data import Collator
from experiments.vol_autodec.model import AutoDecoder
from experiments.vol_autodec.problem import VolProblem
from nsv.method import EpochContext, Method
from nsv.train import reduce_epoch

log = logging.getLogger(__name__)


def with_params(model: AutoDecoder, batch: TensorDict, deterministic: bool) -> tuple[TensorDict, torch.Tensor, tuple]:
    """Attach the slice parameters of a posterior draw (the mean when ``deterministic``) to a device batch."""
    params, mu, factor = model.posterior(batch["codebook_id"], batch["sample_id"], batch["slice_times"], deterministic)
    return batch.set("params", params), mu, factor


def train(
    model: AutoDecoder,
    method: Method,
    problem: VolProblem,
    dataset: Dataset,
    collator: Collator,
    optimizer: torch.optim.Optimizer,
    lr_schedulers: list[torch.optim.lr_scheduler.LRScheduler],
    num_epochs: int,
    batch_size: int,
    beta: float,
    clip_grad_norm: float,
    generator: torch.Generator | None,
    device: str,
    output_dir: Path,
    checkpoint_every: int,
) -> None:
    """Train on shuffled minibatches of posterior draws with the loss ``terms + beta KL``, stepping
    every scheduler of ``lr_schedulers`` once per epoch.

    Method phases (``ctx.batches``) see the posterior means of a fresh shuffled pass.
    Every epoch appends its batch averaged metrics (minimum for ``*min-c``), including the method's
    ``train-*`` violation statistics, to ``metrics.csv``;
    state dicts of the model and the method's networks are saved every ``checkpoint_every`` epochs.
    """
    params = [p for group in optimizer.param_groups for p in group["params"]]

    def loader():
        return DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collator, drop_last=True)

    def attach_points(batch: TensorDict) -> TensorDict:
        return batch.set("points", problem.points(generator, len(batch)).to(device))

    def batches():
        for collated in loader():
            with torch.no_grad():
                batch, _, _ = with_params(model, collated.to(device), True)
            yield attach_points(batch)

    rows = []
    for epoch in range(num_epochs):
        start = time.time()
        row = {"epoch": epoch} | method.on_epoch_start(model, EpochContext(epoch, batches))
        records = []
        for collated in loader():
            batch, mu, factor = with_params(model, collated.to(device), False)
            terms, metrics = method.loss(model, attach_points(batch))
            metrics |= method.train_violations
            kl = model.kl_divergence(mu, factor, batch["slice_times"])
            total = sum(terms.values()) + beta * kl
            optimizer.zero_grad()
            total.backward(inputs=params)
            grad_norm = torch.nn.utils.clip_grad_norm_(params, clip_grad_norm)
            optimizer.step()
            records.append({k: v.detach() for k, v in terms.items()} | {"kl": kl.detach(), "total": total.detach(), "grad-norm": grad_norm} | metrics)
        epoch_metrics = reduce_epoch(records)
        row |= epoch_metrics
        row |= method.on_epoch_end(model, EpochContext(epoch, batches))
        row |= {"gp-lengthscale": model.gp_prior.lengthscale, "gp-variance": model.gp_prior.variance, "lr": optimizer.param_groups[0]["lr"]}
        row = {k: float(v) for k, v in row.items()} | {"time": time.time() - start}
        for scheduler in lr_schedulers:
            scheduler.step()
        log.info("Epoch %s: %s", epoch, ", ".join(f"{k}: {v:.4g}" for k, v in row.items() if k != "epoch"))
        rows.append(row)
        pd.DataFrame(rows).to_csv(output_dir / "metrics.csv", index=False)
        if (epoch + 1) % checkpoint_every == 0 or epoch == num_epochs - 1:
            save(model, method, output_dir / "checkpoints" / f"epoch_{epoch + 1:04d}")
        if device == "mps":
            torch.mps.synchronize()
            gc.collect()
            torch.mps.empty_cache()


def save(model: AutoDecoder, method: Method, path: Path) -> None:
    """State dicts of the model and of the method's slack or multiplier network."""
    path.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path / "model.pt")
    for key in ("slack_net", "multiplier_net"):
        if hasattr(method, key):
            torch.save(getattr(method, key).state_dict(), path / f"{key}.pt")
