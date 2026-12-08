"""Drift figures and threshold crossing statistics of every seed of a finished drift run."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from experiments.monotone.drift.plotting import plot_full_with_zoom, plot_zoom_row, zoom
from experiments.monotone.trajectory import load
from experiments.plotting import FIGURE_SCALE, TEXT_WIDTH, apply_style, label_box

LABELS = {
    "nsv": "Neural slack",
    "hinge": "Exact slack",
    "pen": "Penalty",
    "lag": "Lagrangian",
    "alm": "ALM",
}
COLORS = {
    "nsv": "#00B945",
    "hinge": "darkgreen",
    "pen": "#9e9e9e",
    "lag": "#845B97",
    "alm": "brown",
}
X_RANGE = (-1.0, 1.0)
TAIL_EPOCHS = 1000
ZOOM_X = (-0.3, 0.3)
ROW_EPOCHS = 100
ZOOM_EPOCHS = None


def threshold_statistics(values: np.ndarray, threshold: float) -> dict[str, float]:
    """Occupancy, crossings and excursion lengths below ``threshold`` of ``values: [epochs, points]``.

    Excursions are clipped to the window; a value below the threshold at the first epoch is not a downcrossing.
    """
    below = values < threshold
    lengths = []
    for column in below.T:
        edges = np.diff(np.concatenate(([False], column, [False])).astype(int))
        lengths += (np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)).tolist()
    return {
        "epoch_fraction": below.any(axis=1).mean(),
        "space_time_fraction": below.mean(),
        "downcrossings_per_point": (~below[:-1] & below[1:]).sum(axis=0).mean(),
        "upcrossings_per_point": (below[:-1] & ~below[1:]).sum(axis=0).mean(),
        "observed_excursion_mean_epochs": np.mean(lengths) if lengths else 0.0,
        "observed_excursion_max_epochs": max(lengths) if lengths else 0.0,
        "max_shortfall": np.maximum(threshold - values, 0).max(),
        "initial_below_fraction": below[0].mean(),
        "final_below_fraction": below[-1].mean(),
    }


def _save(fig: plt.Figure, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"), dpi=200)
    plt.close(fig)


def plot_replayed_margin(runs: dict[str, Path], tail_epochs, zoom_epochs) -> plt.Figure:
    """One row per run with its ``min_x c`` over the whole recorded lattice against NSV's ``eps + min_x s``, the
    ``replayed_min`` margin, in the epoch window of :func:`plot_zoom_row` with the same arguments; the rows share both
    axes. Runs with multipliers (the Lagrangian, ALM) add their ``max_x lambda`` on a right axis of their own scale.

    Row ``t`` of the slack trajectory is the margin of step ``t``, row ``t`` of a derivative trajectory the profile
    after it and the multipliers logged at epoch ``t`` those of step ``t``; all are drawn at the one based epoch
    ``t + 1``, as in the heatmaps.
    """
    slack = np.load(runs["nsv"] / "slack_trajectory.npz")["slack"].min(axis=1)
    fig, axes = plt.subplots(len(runs), 1, figsize=(FIGURE_SCALE * TEXT_WIDTH, FIGURE_SCALE * (1.3 * len(runs) + 0.5)), sharex=True, sharey=True, constrained_layout=True)
    for ax, (name, run_dir) in zip(axes, runs.items()):
        epochs, x, dfdx = load(run_dir)
        values, _, (first, last) = zoom(epochs + 1, x, dfdx.T, (x[0], x[-1]), tail_epochs, zoom_epochs)
        shown = np.arange(first, last + 1)
        ax.grid(True)
        ax.axhline(0, color="red", linestyle=":")
        ax.plot(shown, slack[shown - 1], color="C2", linestyle="--")
        ax.plot(shown, values.min(axis=0), color=COLORS[name])
        label_box(ax, LABELS[name])
        metrics = pd.read_csv(run_dir / "metrics.csv")
        if "lam-dfdx-max" in metrics:
            lam = metrics.set_index(metrics["epoch"].astype(int) + 1)["lam-dfdx-max"]
            twin = ax.twinx()
            twin.plot(shown, lam.loc[shown], color="gray", linestyle="-.", label=r"$\max_x \lambda$")
            twin.grid(True)
            twin.legend(loc="upper right")
    axes[-1].set_xlim(first, last)
    axes[-1].set_xlabel("Epoch $t$")
    handles = [
        plt.Line2D([], [], color="black", label=r"$\min_x \partial_x f^{\theta_t}$"),
        plt.Line2D([], [], color="C2", linestyle="--", label=r"$\min_x s^{\phi_{t-1}}$ (Neural slack)"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False)
    return fig


def regenerate(output_dir: Path) -> None:
    """Write ``seed_<seed>/tail_results.csv``, the ``drifting_*_zero`` figures and ``replayed_margin`` of every seed.

    Statistics use the trajectory points within ``X_RANGE`` over the last ``TAIL_EPOCHS`` epochs, at threshold
    zero; the dense tail statistics use the logged evaluations. Runs are drawn in the order NSV, then ``cfg.arms``.
    """
    cfg = OmegaConf.load(output_dir / ".hydra" / "config.yaml")
    apply_style(usetex=True)
    for seed in cfg.seeds:
        pair_dir = output_dir / f"seed_{seed}"
        runs = {name: pair_dir / name for name in ["nsv", *cfg.arms]}
        rows = []
        for name, run_dir in runs.items():
            epochs, x, dfdx = load(run_dir)
            tail = epochs >= epochs[-1] + 1 - TAIL_EPOCHS
            inside = (x >= X_RANGE[0]) & (x <= X_RANGE[1])
            values = dfdx[tail][:, inside]
            row = {"name": name, "tail_epochs": len(values), "trajectory_points": int(inside.sum())}
            row |= {f"tail_zero_{k}": v for k, v in threshold_statistics(values, 0.0).items()}
            metrics = pd.read_csv(run_dir / "metrics.csv")
            dense = metrics[metrics["epoch"] >= epochs[-1] + 1 - TAIL_EPOCHS].dropna(subset=["eval-min-c", "mae"])
            row |= {
                "endpoint_mae": metrics["mae"].dropna().iloc[-1],
                "tail_mae": dense["mae"].mean(),
                "tail_dense_observations": len(dense),
                "tail_dense_zero_epoch_fraction": (dense["eval-min-c"] < 0).mean(),
                "tail_dense_min_c": dense["eval-min-c"].min(),
            }
            rows.append(row)
        pd.DataFrame(rows).to_csv(pair_dir / "tail_results.csv", index=False)
        _save(plot_zoom_row(runs, LABELS, ZOOM_X, ROW_EPOCHS, ZOOM_EPOCHS, 0.0), pair_dir / "drifting_zoom_row_zero")
        _save(plot_full_with_zoom(runs, LABELS, ZOOM_X, ROW_EPOCHS, ZOOM_EPOCHS, 0.0), pair_dir / "drifting_full_with_zoom_zero")
        _save(plot_replayed_margin(runs, ROW_EPOCHS, ZOOM_EPOCHS), pair_dir / "replayed_margin")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    regenerate(parser.parse_args().output_dir)
