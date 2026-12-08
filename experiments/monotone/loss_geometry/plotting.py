"""Figures of the loss geometry sweep."""

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from experiments.plotting import ROW_WIDTH_DOUBLE_COLUMN, grid_legend, label_box, panel_grid

COLORS = ("#1965B0", "#7BAFDE", "#4EB265", "#F7F056", "#EE8026")
MARKERS = ("o", "s", "^", "D", "v")
HINGE = "Exact slack"
NSV = {"nsv_exp": "Neural slack"}
PANELS = (*NSV.values(), HINGE)


def condition(key: str, half_life: float) -> str:
    """Name of a run's method in tables and figures; the EMA at ``h = 0`` is the exact slack."""
    if key == "ema":
        return HINGE if half_life == 0 else rf"EMA, $h={half_life:g}$"
    return NSV[key]


def geometry_label(sigma: float, long: bool) -> str:
    if np.isinf(sigma):
        return "Identity"
    return rf"Scaled asinh, $\sigma={sigma:g}$" if long else rf"$\sigma={sigma:g}$"


def plot_heatmaps(table: pd.DataFrame) -> plt.Figure:
    """Tail MAE and tail violation frequency over geometry and rho, one row per panel condition."""
    sigmas = sorted(table["sigma"].unique(), reverse=True)
    rhos = sorted(table["method.rho"].unique())
    table = table[table["condition"].isin(PANELS)]
    fig, axes = plt.subplots(len(PANELS), 2, figsize=(ROW_WIDTH_DOUBLE_COLUMN, 5.7), squeeze=False, sharex=True, constrained_layout=True)
    for column, (metric, cmap, bar) in enumerate((("tail_mae_mean", "viridis", "Mean tail MAE"), ("tail_mean", "magma", "Fraction of tail checkpoints"))):
        finite = table[metric][np.isfinite(table[metric])]
        vmin, vmax = (0.0, 1.0) if metric == "tail_mean" else (finite.min(), finite.max())
        for row, label in enumerate(PANELS):
            frame = table[table["condition"] == label].set_index(["sigma", "method.rho"])[metric]
            values = np.array([[frame[s, r] for r in rhos] for s in sigmas])
            ax = axes[row, column]
            image = ax.imshow(np.ma.masked_invalid(values), aspect="auto", interpolation="nearest", cmap=cmap, vmin=vmin, vmax=vmax if vmax > vmin else vmin + 1.0)
            ax.set_yticks(range(len(sigmas)), [geometry_label(s, False) for s in sigmas])
            ax.set_xticks(range(len(rhos)), [f"{r:,.0f}" for r in rhos])
            ax.set_title(label, loc="left", fontsize="small")
            if column == 0:
                ax.set_ylabel(r"Geometry (scaled asinh $\sigma$)")
            if row == len(PANELS) - 1:
                ax.set_xlabel(r"Penalty weight $\rho$")
            ax.set_xticks(np.arange(-0.5, len(rhos)), minor=True)
            ax.set_yticks(np.arange(-0.5, len(sigmas)), minor=True)
            ax.grid(which="minor", color="white", linewidth=1.0)
            ax.tick_params(which="minor", bottom=False, left=False)
        fig.colorbar(image, ax=axes[:, column].tolist(), shrink=0.82, pad=0.025).set_label(bar)
    return fig


def plot_endpoint_curves(table: pd.DataFrame) -> plt.Figure:
    """Endpoint MAE (top row) and eta_max (bottom row) over rho per geometry, for NSV and the exact slack (columns).

    A :func:`panel_grid`, to sit beside the slack selection figure, over fully finite cells. MAE curves are seed means
    with std error bars; eta_max curves are medians with min and max error bars over the infeasible seeds
    (``eta_max_violated_*`` of ``table``), and 0 where every seed is feasible.
    """
    sigmas = sorted(table["sigma"].unique(), reverse=True)
    rhos = np.array(sorted(table["method.rho"].unique()))
    seeds = int(table["n_total"].max())
    fig, axes = panel_grid()
    rows = (("mae", "mean", r"$\delta_{\mathrm{mae}}$"), ("eta_max_violated", "median", r"$\eta_{\max}$"))
    for row, (metric, centre, ylabel) in enumerate(rows):
        axes[row, 0].set_ylabel(ylabel)
        for column, label in enumerate(PANELS):
            axis = axes[row, column]
            label_box(axis, label)
            for i, sigma in enumerate(sigmas):
                line = table[(table["condition"] == label) & (table["sigma"] == sigma)].set_index("method.rho").reindex(rhos)
                finite = ((line["n_finite"] == line["n_total"]) & (line["n_total"] == seeds)).to_numpy()
                value = np.where(finite, line[f"{metric}_{centre}"], np.nan)
                if metric == "mae":
                    spread = np.where(finite, line["mae_std"], np.nan)
                else:
                    spread = [value - np.where(finite, line[f"{metric}_min"], np.nan), np.where(finite, line[f"{metric}_max"], np.nan) - value]
                axis.errorbar(rhos, value, yerr=spread, color=COLORS[i], linestyle="none", elinewidth=1.4, capsize=2.0, capthick=1.4, alpha=0.35)
                axis.plot(rhos, value, color=COLORS[i], marker=MARKERS[i], markersize=3.0, linewidth=1.3, label=r"$\infty$" if np.isinf(sigma) else f"${sigma:g}$")
            axis.grid(True, which="both", alpha=0.25, linewidth=0.4)
    axes[0, 0].set_xscale("log")
    axes[0, 0].set_xticks(rhos, ["1" if r == 1 else f"{r / 1000:g}k" if r >= 1000 else f"{r:g}" for r in rhos])
    axes[0, 0].xaxis.set_minor_locator(mticker.NullLocator())
    axes[0, 0].set_xlim(rhos[0] / 1.6, rhos[-1] * 1.6)
    axes[1, 0].set_yscale("symlog", linthresh=1.0e-9)
    axes[1, 0].set_yticks([0.0, *10.0 ** np.arange(-8, 1, 2)])
    axes[1, 0].set_ylim(0, 1.0e2)
    axes[0, 0].set_ylim(bottom=0)
    for axis in axes[1]:
        axis.set_xlabel(r"$\rho$")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    grid_legend(fig, handles, labels, r"$\sigma:$")
    return fig
