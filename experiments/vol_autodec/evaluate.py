"""Static arbitrage and fit of the fitted surfaces of a trained volatility autodecoder."""

from pathlib import Path

import pandas as pd
import torch
from tensordict import TensorDict
from torch import Tensor
from torch.utils.data import DataLoader, Subset

from experiments.vol_autodec.data import Collator, tagged
from experiments.vol_autodec.load import load_run
from experiments.vol_autodec.model import AutoDecoder
from experiments.vol_autodec.problem import VolProblem
from experiments.vol_autodec.train import with_params


def with_grid(batch: TensorDict, num_points: int, k_range: tuple[float, float]) -> TensorDict:
    """Attach one evaluation grid of ``num_points`` log-moneyness values on ``k_range`` to every surface."""
    k = torch.linspace(*k_range, num_points, dtype=batch["slice_times"].dtype, device=batch.device).expand(len(batch), -1)
    return batch.set("points", TensorDict({"cal": k, "str": k}, batch_size=batch.batch_size))


def surface_statistics(c: TensorDict) -> dict[str, Tensor]:
    """Per surface ``[B]`` violation counts of a constraint profile with entries ``[B, ...]``, NaN where undefined.

    Per key ``k``: the number of defined cells ``{k}-n``, of violating cells ``c < 0`` (``-n-violating``),
    the summed shortfall ``relu(-c)`` (``-shortfall``) and the minimum (``-min-c``). Counts rather than rates,
    so that surfaces pool by summation.
    """
    stats = {}
    for k, ck in c.items():
        ck = ck.detach().flatten(start_dim=1)
        stats |= {
            f"{k}-n": (~ck.isnan()).sum(1),
            f"{k}-n-violating": (ck < 0).sum(1),
            f"{k}-shortfall": torch.where(ck < 0, -ck, 0.0).sum(1),
            f"{k}-min-c": ck.nan_to_num(nan=torch.inf).amin(1),
        }
    return stats


def absolute_error(model: AutoDecoder, batch: TensorDict) -> tuple[Tensor, Tensor]:
    """Per surface ``[B]`` sum of absolute mid implied volatility errors over the quotes, and their number."""
    k = batch["log_moneyness"]
    t = batch["slice_times"].squeeze(-1)[:, None]
    mid = batch["implied_volatility_mid"]
    is_valid = ~(k.isnan() | t.isnan()) & mid.isfinite()
    prediction = model.decode_nodes(batch["params"][:, None], t.nan_to_num(nan=1.0), k.nan_to_num(nan=0.0))
    return torch.where(is_valid, (prediction - mid).abs(), 0.0).sum(dim=(1, 2)), is_valid.sum(dim=(1, 2))


def evaluate_surfaces(
    model: AutoDecoder,
    problem: VolProblem,
    loader: DataLoader,
    deterministic: bool,
    num_points: int,
    k_range: tuple[float, float],
    device: str,
) -> pd.DataFrame:
    """One row per surface of ``loader``: its codebook and sample id, :func:`surface_statistics` on the
    evaluation grid and :func:`absolute_error` (``abs-error``, ``n-quotes``), at the posterior mean when
    ``deterministic`` and at one posterior draw otherwise."""
    frames = []
    for collated in loader:
        with torch.no_grad():
            batch, _, _ = with_params(model, collated.to(device), deterministic)
            error, n_quotes = absolute_error(model, batch)
        stats = surface_statistics(problem.constraints(model, with_grid(batch, num_points, k_range)))
        columns = {"codebook_id": batch["codebook_id"], "sample_id": batch["sample_id"], "abs-error": error, "n-quotes": n_quotes} | stats
        frames.append(pd.DataFrame({k: v.cpu().numpy() for k, v in columns.items()}))
    return pd.concat(frames, ignore_index=True)


def evaluate_run(
    run_dir: Path,
    device: str,
    batch_size: int,
    num_points: int,
    k_range: list[float],
    aggregate_posterior: dict,
) -> pd.DataFrame:
    """Evaluate a finished run on its fitted surfaces and write the rows to ``run_dir/evaluation.csv``.

    Two regimes (column ``regime``): ``fitted_mean`` evaluates every training surface at its posterior mean;
    ``aggregate_posterior`` draws ``aggregate_posterior['num_surfaces']`` training surfaces with replacement and
    one posterior draw of each, both from ``aggregate_posterior['seed']``.
    """
    cfg, datasets, problem, model, _ = load_run(run_dir, [f"device={device}"])
    model.requires_grad_(False)
    dataset = tagged(datasets)
    collator = Collator(cfg.model.max_slices, cfg.k_bucket)
    k_range = tuple(k_range)
    fitted = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collator)
    indices = torch.randint(len(dataset), (aggregate_posterior["num_surfaces"],), generator=torch.Generator().manual_seed(aggregate_posterior["seed"]))
    sampled = DataLoader(Subset(dataset, indices.tolist()), batch_size=batch_size, shuffle=False, collate_fn=collator)
    fitted_rows = evaluate_surfaces(model, problem, fitted, True, num_points, k_range, device).assign(regime="fitted_mean")
    torch.manual_seed(aggregate_posterior["seed"])
    sampled_rows = evaluate_surfaces(model, problem, sampled, False, num_points, k_range, device).assign(regime="aggregate_posterior")
    rows = pd.concat([fitted_rows, sampled_rows], ignore_index=True)
    rows.to_csv(run_dir / "evaluation.csv", index=False)
    return rows
