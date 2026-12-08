"""Figure of the penalty and NSV trajectories: loss and worst constraint value over training."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.barrier.slack_selection.regenerate import WIDTH
from experiments.plotting import apply_style, panel_grid

COLORS = {"pen": "#9e9e9e", "nsv": "#00B945"}
LABELS = {"pen": "Penalty", "nsv": "Neural slack"}
LOSSES = {"pen": r"$\mathcal{L}_{\text{hinge},1}(\theta)$", "nsv": r"$\mathcal{L}_\text{slack}(\theta,\phi)$"}
LINTHRESH_LOSS = 1e-9
LINTHRESH_C = 1e-4


def plot(runs: dict[str, pd.DataFrame]) -> plt.Figure:
    """Loss per epoch (top row) and worst constraint value on the training points of each epoch and on the evaluation
    points (bottom row), one column per run of ``runs``, keyed as ``LABELS``.

    The loss is the hinge loss of the penalty run and the slack loss of the NSV run, both ``total``.
    """
    fig, axes = panel_grid(WIDTH)
    for column, (key, metrics) in enumerate(runs.items()):
        loss, c_min = axes[:, column]
        loss.set_title(LABELS[key])
        color = COLORS[key]
        loss.plot(metrics["epoch"], metrics["total"], color=color, linewidth=0.6, label=LOSSES[key])
        loss.legend(loc="upper right")
        evaluated = metrics.dropna(subset=["eval-min-c"])
        c_min.plot(metrics["epoch"], metrics["train-min-c"], color=color, linewidth=0.4, alpha=0.35, label=r"$\pi_\text{train}$")
        c_min.plot(evaluated["epoch"], evaluated["eval-min-c"], color=color, linewidth=1.0, label=r"$\pi_\text{eval}$")
        c_min.axhline(0.0, color="0.3", linestyle="--", linewidth=0.8)
        c_min.legend(loc="lower right")
        c_min.set_xlabel("epoch")
        for axis in (loss, c_min):
            axis.grid(True, which="major", alpha=0.25, linewidth=0.4)
    axes[0, 0].set_yscale("symlog", linthresh=LINTHRESH_LOSS)
    axes[0, 0].set_yticks([0.0, *10.0 ** np.arange(-9, 1, 3)])
    axes[0, 0].set_ylim(0.0, 1.0e1)
    axes[0, 0].set_ylabel(r"$\mathcal{L}$")
    axes[1, 0].set_yscale("symlog", linthresh=LINTHRESH_C)
    axes[1, 0].set_yticks([-1.0, -1.0e-2, 0.0, 1.0e-2])
    axes[1, 0].set_ylabel(r"$c^\theta_{\min}$")
    return fig


def regenerate(output_dir: Path) -> None:
    """Write ``trajectory.pdf`` from the penalty and NSV runs of ``output_dir``."""
    runs = {}
    for key in LABELS:
        metrics_path, = output_dir.glob(f"jobs/{key}/**/metrics.csv")
        runs[key] = pd.read_csv(metrics_path)
    apply_style(usetex=True)
    plot(runs).savefig(output_dir / "trajectory.pdf", bbox_inches="tight")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    regenerate(parser.parse_args().output_dir)
