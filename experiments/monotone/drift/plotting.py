"""Heatmaps of derivative trajectories, with values below a threshold masked."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Colormap, ListedColormap, LogNorm
from matplotlib.offsetbox import AnchoredText
from matplotlib.ticker import LogLocator

from experiments.monotone.trajectory import load
from experiments.plotting import FIGURE_SCALE, TEXT_HEIGHT, TEXT_WIDTH


def masked(run_dir: Path, threshold: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One based epochs, lattice and ``dfdx: [points, epochs]`` with values below ``threshold`` as NaN."""
    epochs, x, dfdx = load(run_dir)
    dfdx = dfdx.T.astype(float)
    dfdx[dfdx < threshold] = np.nan
    return epochs + 1, x, dfdx


def zoom(epochs, x, dfdx, zoom_x, tail_epochs, zoom_epochs):
    """The spatial window ``zoom_x`` over the last ``tail_epochs`` epochs, or the inclusive ``zoom_epochs``.

    Returns the sliced values and their ``(x_min, x_max)`` and ``(first, last)`` epoch ranges.
    """
    x_index = np.flatnonzero((x >= zoom_x[0]) & (x <= zoom_x[1]))
    if zoom_epochs is None:
        e_index = np.arange(len(epochs) - min(tail_epochs, len(epochs)), len(epochs))
    else:
        e_index = np.flatnonzero((epochs >= zoom_epochs[0]) & (epochs <= zoom_epochs[1]))
    return dfdx[np.ix_(x_index, e_index)], (x[x_index[0]], x[x_index[-1]]), (int(epochs[e_index[0]]), int(epochs[e_index[-1]]))


COLOR_FLOOR = 1e-4


def shared_scale(arrays: list[np.ndarray]) -> tuple[LogNorm, Colormap]:
    """Logarithmic scale from the smallest to the largest positive value of all arrays, so the colorbar spans what
    is plotted, and ``RdYlGn`` over ``[COLOR_FLOOR, max]`` below a band of its lowest color."""
    positive = np.concatenate([a[np.isfinite(a) & (a > 0)] for a in arrays])
    low, high = (positive.min(), positive.max()) if len(positive) else (COLOR_FLOOR, 1.0)
    cmap = plt.get_cmap("RdYlGn")
    below = round(cmap.N * max(np.log(COLOR_FLOOR / low), 0.0) / np.log(high / low))
    colors = np.concatenate([np.tile(cmap(0.0), (below, 1)), cmap(np.linspace(0.0, 1.0, cmap.N - below))])
    return LogNorm(vmin=low, vmax=high), ListedColormap(colors)


def _heatmap(ax, values, x_range, epoch_range, norm, cmap):
    image = ax.imshow(values, aspect="auto", origin="lower", cmap=cmap, norm=norm, extent=[*epoch_range, *x_range], interpolation="nearest")
    if x_range[0] < 0 < x_range[1]:
        ax.axhline(0, color="black", linestyle=":", linewidth=0.8, alpha=0.3)
    return image


def plot_zoom_row(runs: dict[str, Path], labels: dict[str, str], zoom_x, tail_epochs, zoom_epochs, threshold: float) -> plt.Figure:
    """One zoomed heatmap per method in a row, masked below ``threshold``, with a shared color scale."""
    panels = [(name, *zoom(*masked(run, threshold), zoom_x, tail_epochs, zoom_epochs)) for name, run in runs.items()]
    norm, cmap = shared_scale([p[1] for p in panels])
    fig, axes = plt.subplots(1, len(panels), figsize=(FIGURE_SCALE * TEXT_WIDTH, FIGURE_SCALE * 1.55), sharey=True, gridspec_kw={"wspace": 0.08}, squeeze=False)
    axes = axes[0]
    for ax, (name, values, x_range, epoch_range) in zip(axes, panels):
        image = _heatmap(ax, values, x_range, epoch_range, norm, cmap)
        ax.set_title(labels[name])
        ax.set_xlabel("Epoch")
        ax.set_box_aspect(1)
        for location, label in zip(ax.get_xticks(), ax.get_xticklabels()):
            if np.isclose(location, epoch_range[0]):
                label.set_horizontalalignment("left")
            elif np.isclose(location, epoch_range[1]):
                label.set_horizontalalignment("right")
    axes[0].set_ylabel(r"$x$")
    axes[0].set_yticks([zoom_x[0], *[t for t in axes[0].get_yticks() if zoom_x[0] < t < zoom_x[1]], zoom_x[1]])
    axes[0].set_ylim(*zoom_x)
    fig.subplots_adjust(left=0.06, right=0.92, top=0.95, bottom=0.22)
    axes[-1].apply_aspect()
    box, span = axes[-1].get_position(), 0.92 - 0.06
    cax = fig.add_axes([box.x1 + 0.02 * span, box.y0, 0.018 * span, box.height])
    colorbar = fig.colorbar(image, cax=cax)
    colorbar.ax.yaxis.set_minor_locator(LogLocator(subs=np.arange(2, 10), numticks=100))
    return fig


def plot_full_with_zoom(runs: dict[str, Path], labels: dict[str, str], zoom_x, tail_epochs, zoom_epochs, threshold: float) -> plt.Figure:
    """Per method a row with the full trajectory and its zoom, masked below ``threshold``."""
    rows = []
    for name, run in runs.items():
        epochs, x, dfdx = masked(run, threshold)
        rows.append((name, epochs, x, dfdx, *zoom(epochs, x, dfdx, zoom_x, tail_epochs, zoom_epochs)))
    norm, cmap = shared_scale([r[3] for r in rows] + [r[4] for r in rows])
    n = len(rows)
    size = (FIGURE_SCALE * TEXT_WIDTH, FIGURE_SCALE * (TEXT_HEIGHT - 1.0))
    fig = plt.figure(figsize=size)
    left, right, gap = 0.10, 0.90, 0.02
    top, bottom, row_gap = 0.02, 0.06, 0.02
    height = (1.0 - top - bottom - row_gap * (n - 1)) / n
    inset_height = height - 0.03
    inset_width = inset_height * size[1] / size[0]
    inset_x0 = right - inset_width
    width = inset_x0 - gap - 0.01 - left
    for i, (name, epochs, x, dfdx, values, x_range, epoch_range) in enumerate(rows):
        y0 = 1.0 - top - (i + 1) * height - i * row_gap
        full = fig.add_axes([left, y0, width, height])
        inset = fig.add_axes([inset_x0, y0 + 0.015, inset_width, inset_height])
        image = _heatmap(full, dfdx, (x.min(), x.max()), (int(epochs.min()), int(epochs.max())), norm, cmap)
        _heatmap(inset, values, x_range, epoch_range, norm, cmap)
        full.set_ylabel(r"$x$")
        inset.yaxis.tick_right()
        inset.tick_params(axis="y", labelright=False)
        for ax in (full, inset):
            if i < n - 1:
                ax.tick_params(axis="x", labelbottom=False)
        if i == n - 1:
            full.set_xlabel("Epoch")
        full.add_artist(AnchoredText(labels[name], loc="upper right"))
        full.indicate_inset_zoom(inset, edgecolor="black", alpha=1.0, linewidth=0.6)
    rows_height = 1.0 - top - bottom
    cax = fig.add_axes([right + 0.04, bottom + rows_height / 8, 0.012, 0.75 * rows_height])
    fig.colorbar(image, cax=cax)
    return fig
