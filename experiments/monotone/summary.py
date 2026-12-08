"""Endpoint and tail statistics of monotone sweeps."""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from hydra.core.override_parser.overrides_parser import OverridesParser

from experiments.monotone.orchestrate import RUN_SCRIPT
from experiments.plotting import mean_std, median_range
from experiments.sweep import collect, compose_run

STATISTICS = ("mae", "rate", "cond", "eta_max", "min_c", "tail", "tail_rate", "tail_mae")


def run_statistics(run_dir: Path) -> dict:
    """Endpoint and tail statistics of one run; all ``nan`` when its loss in the tail window is not finite.

    ``mae``, ``rate`` (``eval-dfdx``), ``cond`` (``eval-dfdx-mean / eval-dfdx``, zero when feasible),
    ``eta_max`` (``eval-dfdx-max``) and ``min_c`` (``eval-min-c``) are read at the last epoch;
    ``tail`` is the fraction of evaluations in the run's last ``train.tail_epochs`` epochs with a violation,
    ``tail_rate`` their mean violation rate and ``tail_mae`` their mean MAE.
    The loss (``total``) is logged every epoch and the evaluation only every ``eval_every`` epochs and at the last, so a
    diverged run shows as a non-finite loss and an epoch without evaluation as empty evaluation columns.
    """
    metrics = pd.read_csv(run_dir / "metrics.csv")
    tail_epochs = yaml.safe_load((run_dir / ".hydra" / "config.yaml").read_text())["train"]["tail_epochs"]
    tail = metrics[metrics["epoch"] >= metrics["epoch"].iloc[-1] + 1 - tail_epochs]
    end = metrics.iloc[-1]
    if not np.isfinite(tail["total"]).all():
        return {"finite": False, "feasible": False} | dict.fromkeys(STATISTICS, np.nan)
    tail = tail.dropna(subset=["mae", "eval-dfdx", "eval-dfdx-mean", "eval-dfdx-max", "eval-min-c"])
    return {
        "finite": True,
        "feasible": end["eval-dfdx"] == 0,
        "mae": end["mae"],
        "rate": end["eval-dfdx"],
        "cond": end["eval-dfdx-mean"] / end["eval-dfdx"] if end["eval-dfdx"] > 0 else 0.0,
        "eta_max": end["eval-dfdx-max"],
        "min_c": end["eval-min-c"],
        "tail": (tail["eval-dfdx"] > 0).mean(),
        "tail_rate": tail["eval-dfdx"].mean(),
        "tail_mae": tail["mae"].mean(),
    }


def statistics(output_dir: Path) -> pd.DataFrame:
    """:func:`run_statistics` of every child run of a sweep, with its key, sweep values and seed."""
    children = collect(output_dir)
    stats = pd.DataFrame([run_statistics(d) for d in children["run_dir"]])
    return pd.concat([children, stats], axis=1)


def aggregate(stats: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Per sweep point: ``n_sat``, ``n_total``, ``n_finite`` and mean, std, min and max of the statistics."""
    groups = stats.groupby(by, sort=False, dropna=False)
    out = groups.agg(n_sat=("feasible", "sum"), n_total=("feasible", "size"), n_finite=("finite", "sum"))
    for name in STATISTICS:
        for reduction in ("mean", "std", "min", "max"):
            out[f"{name}_{reduction}"] = groups[name].agg(reduction)
    return out.reset_index()


def summary_cells(stats: pd.DataFrame, index: dict[str, str]) -> pd.DataFrame:
    """String cells for :func:`experiments.plotting.write_table` per sweep point, in the order of ``stats``.

    Parameters
    ----------
    stats : pd.DataFrame
        :func:`statistics` of finite runs, with a label column per key of ``index``.
    index : dict[str, str]
        Label columns to their headers, outermost first.

    Returns
    -------
    pd.DataFrame
        Satisfied seeds, ``mean ± std`` of ``mae`` over all seeds and ``median [min, max]`` of ``eta_max`` over the
        infeasible seeds, NaN (a dash) when every seed is feasible.
    """
    labels, cells = [], []
    for label, group in stats.groupby(list(index), sort=False):
        infeasible = group[~group["feasible"]]
        labels.append(label)
        cells.append({
            r"$N_\text{sat}/N_\text{tot}$": f"{len(group) - len(infeasible)}/{len(group)}",
            r"$\delta_\text{mae}$": mean_std(group["mae"], minus="−"),
            r"$\eta_\text{max}$": median_range(infeasible["eta_max"], minus="−") if len(infeasible) else np.nan,
        })
    return pd.DataFrame(cells, index=pd.MultiIndex.from_tuples(labels, names=list(index.values())))


def save_selection(output_dir: Path, stats: pd.DataFrame, point: pd.Series, by: list[str], path: Path) -> Path:
    """Write the selected point's run config to ``path`` and return the run directory of its first seed.

    The config is composed from the sweep's copy of its configs with the overrides that run was
    launched with, other than the seed: a resume rewrites a finished run's saved config, so it is not
    copied. The written config is a starting point for a checked in named run config.
    """
    match = np.logical_and.reduce([stats[k] == point[k] for k in by])
    first = stats[match].sort_values("seed").iloc[0]
    launched = OverridesParser.create().parse_overrides(yaml.safe_load((first["run_dir"] / ".hydra" / "overrides.yaml").read_text()))
    overrides = [o.input_line for o in launched if o.key_or_group != "seed"]
    path.parent.mkdir(exist_ok=True)
    path.write_text(compose_run(RUN_SCRIPT, output_dir, first["key"], overrides))
    return first["run_dir"]
