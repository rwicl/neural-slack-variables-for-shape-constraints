"""Generate the monotone SIREN penalty-vs-NSV training-dynamics zoom plot.

Usage: ``dynamics.py <run>``; writes ``metrics_over_training_pen_nsv_zoom.{pdf,png}`` into ``<run>``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


OUTPUT_NAME = "metrics_over_training_pen_nsv_zoom"

GREEN = "#18bf5b"
GRAY = "#a8a8a8"
LINTHRESH = 1e-8
ZOOM_HEIGHT = 0.9


def read_metrics(run_dir: Path, method: str, seed: str) -> pd.DataFrame:
    seed_dir, = (run_dir / "jobs" / method).glob(f"**/{seed}")
    return pd.read_csv(seed_dir / "metrics.csv")


def series_points(
    df: pd.DataFrame,
    column: str,
    min_epoch: int | None = None,
) -> pd.DataFrame:
    data = df[["epoch", column]].dropna()
    if min_epoch is not None:
        data = data[data["epoch"] >= min_epoch]
    return data


def finite_values(*series: pd.Series) -> np.ndarray:
    values = np.concatenate([s.to_numpy(dtype=float) for s in series])
    return values[np.isfinite(values)]


def symlog_upper(*series: pd.Series) -> float:
    values = finite_values(*series)
    values = values[values > 0]
    return values.max() * 1.35


def setup_axis(ax: plt.Axes, scale: str) -> None:
    if scale == "symlog":
        ax.set_yscale("symlog", linthresh=LINTHRESH, linscale=0.6)
    elif scale == "log":
        ax.set_yscale("log")
    ax.set_axisbelow(True)
    ax.grid(True, color="0.75", alpha=0.45, zorder=0)
    ax.minorticks_on()
    ax.tick_params(direction="in", which="both", top=True, right=True)


def plot_row(
    ax_full: plt.Axes,
    ax_zoom: plt.Axes,
    rows: list[tuple[pd.DataFrame, str, str, str]],
    ylabel: str,
    scale: str,
    tail_start: int,
    *,
    align_zero_buffer: bool = False,
) -> None:
    xmin = min(df["epoch"].min() for df, *_ in rows)
    xmax = max(df["epoch"].max() for df, *_ in rows)
    setup_axis(ax_full, scale)
    setup_axis(ax_zoom, scale)
    ax_full.axvspan(xmin, tail_start, color="0.88", alpha=0.75, zorder=0.1)

    tail_values = []
    for df, column, label, color in rows:
        full = series_points(df, column)
        tail = series_points(df, column, tail_start)
        zorder = 5 if label == "Neural slack" else 4
        ax_full.plot(
            full["epoch"],
            full[column],
            color=color,
            lw=2.2,
            label=label,
            zorder=zorder,
        )
        ax_zoom.plot(
            tail["epoch"],
            tail[column],
            color=color,
            lw=2.2,
            label=label,
            zorder=zorder,
        )
        tail_values.append(tail[column])

    ax_full.set_ylabel(ylabel)
    ax_full.set_xlim(xmin, xmax)
    ax_zoom.set_xlim(tail_start, xmax)
    ax_full.relim()
    ax_full.autoscale_view(scalex=False, scaley=True)
    full_ylim = ax_full.get_ylim()

    if align_zero_buffer:
        ax_zoom.set_ylim(full_ylim[0], symlog_upper(*tail_values))

    ax_zoom.yaxis.tick_right()
    ax_zoom.yaxis.set_label_position("right")
    ax_zoom.tick_params(labelleft=False, labelright=True)
    ax_full.indicate_inset_zoom(
        ax_zoom,
        edgecolor="black",
        alpha=1.0,
        linewidth=0.8,
    )
    ax_full.set_xlim(xmin, xmax)


def build_figure(
    run_dir: Path,
    seed: str,
    tail_epochs: int,
) -> plt.Figure:
    hinge = read_metrics(run_dir, "pen", seed)
    hinge["hinge-dfdx"] = hinge["hinge-dfdx"] / hinge["rho"]
    nsv = read_metrics(run_dir, "nsv", seed)
    tail_start = int(max(hinge["epoch"].max(), nsv["epoch"].max()) - tail_epochs + 1)

    mpl.rcParams["text.usetex"] = True
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 13,
            "axes.titlesize": 15,
            "axes.labelsize": 14,
            "legend.fontsize": 13,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "mathtext.fontset": "dejavuserif",
        }
    )
    fig, axes = plt.subplots(
        nrows=4,
        ncols=2,
        figsize=(10.2, 11.0),
        gridspec_kw={
            "width_ratios": [4.0, 6.0],
            "hspace": 0.20,
            "wspace": 0.05,
        },
    )
    for ax in axes[:, 1]:
        x0, y0, width, height = ax.get_position().bounds
        ax.set_position([x0, y0 + 0.5 * (1 - ZOOM_HEIGHT) * height, width, ZOOM_HEIGHT * height])
    plot_row(
        axes[0, 0],
        axes[0, 1],
        [(nsv, "mae", "Neural slack", GREEN), (hinge, "mae", "Penalty", GRAY)],
        r"$\delta_\mathrm{mae}$",
        "linear",
        tail_start,
    )
    plot_row(
        axes[1, 0],
        axes[1, 1],
        [(nsv, "eval-dfdx", "Neural slack", GREEN), (hinge, "eval-dfdx", "Penalty", GRAY)],
        r"$\eta_\mathrm{rate}$",
        "symlog",
        tail_start,
        align_zero_buffer=True,
    )
    plot_row(
        axes[2, 0],
        axes[2, 1],
        [(hinge, "hinge-dfdx", "Penalty", GRAY)],
        r"$\mathcal{L}_\mathrm{hinge}$",
        "symlog",
        tail_start,
        align_zero_buffer=True,
    )
    plot_row(
        axes[3, 0],
        axes[3, 1],
        [(nsv, "slack-dfdx", "Neural slack", GREEN)],
        r"$\mathcal{L}_\mathrm{slack}$",
        "log",
        tail_start,
    )
    axes[3, 0].set_xlabel("Epoch")
    for ax in axes[:-1, :].ravel():
        ax.tick_params(labelbottom=False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.065),
        ncol=len(handles),
        frameon=False,
        columnspacing=1.6,
        handlelength=1.8,
    )
    return fig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--seed", default="seed_99")
    parser.add_argument("--tail-epochs", type=int, default=1000)
    parser.add_argument("--dpi", type=int, default=200)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    fig = build_figure(args.run_dir, args.seed, args.tail_epochs)
    output_prefix = args.run_dir / OUTPUT_NAME
    fig.savefig(output_prefix.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_prefix.with_suffix(".png"), dpi=args.dpi, bbox_inches="tight")


if __name__ == "__main__":
    main()
