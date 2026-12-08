"""Slack selection figure and tables from a finished sweep."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.stats import gmean, gstd

from experiments.monotone.loss_geometry.plotting import COLORS, MARKERS
from experiments.monotone.summary import aggregate, statistics, summary_cells
from experiments.plotting import apply_style, grid_legend, label_box, panel_grid, save_grid
from experiments.plotting import write_table as write_cells

CELL = ["architecture", "width", "ratio"]
ARCHITECTURES = ("mlp", "siren")
METRICS = ("mae", "slack_loss")
TITLES = {
    "mae": r"$\delta_{\mathrm{mae}}$",
    "slack_loss": r"$\mathcal{L}_{\mathrm{slack}}(\theta,\phi)$",
    "mlp": r"$\mathcal{S}=\mathrm{MLP}$",
    "siren": r"$\mathcal{S}=\mathrm{SIREN}$",
}


def cells(stats: pd.DataFrame) -> pd.DataFrame:
    """Per architecture, width and slack to primary learning rate ratio: :func:`aggregate` and the
    mean, std, min and max over the finite seeds and the geometric mean and std of the endpoint slack loss."""
    slack_loss = stats.groupby(CELL)["slack_loss"].agg(["mean", "std", "min", "max", gmean, gstd]).add_prefix("slack_loss_")
    return aggregate(stats, CELL).merge(slack_loss.reset_index(), on=CELL)


def runs(output_dir: Path, primary_lr: float) -> pd.DataFrame:
    """:func:`statistics` of every run with its architecture, width, learning rate ratio and endpoint
    slack loss, which is ``nan`` for a run that is not finite."""
    stats = statistics(output_dir)
    stats[["architecture", "width"]] = stats["slack"].str.split("_", expand=True)
    stats["width"] = stats["width"].astype(int)
    stats["ratio"] = stats["method.slack_lr"] / primary_lr
    slack_loss = [pd.read_csv(d / "metrics.csv")["slack-dfdx"].iloc[-1] for d in stats["run_dir"]]
    stats["slack_loss"] = np.where(stats["finite"], slack_loss, np.nan)
    return stats


def _ratio(value: float) -> str:
    return f"1/{1 / value:g}" if value < 1 else f"{value:g}"


def plot(table: pd.DataFrame) -> plt.Figure:
    """MAE (top row) and slack loss (bottom row) over width, per slack architecture (column) and learning rate ratio.

    A :func:`panel_grid`; the panels of a metric share their y axis. Curves are over cells whose seeds are all finite:
    means with std error bars for MAE, geometric means with error bars at one geometric std for the slack loss; black
    crosses mark cells with an infeasible seed.
    """
    ratios = sorted(table["ratio"].unique())
    widths = sorted(table["width"].unique())
    fig, axes = panel_grid()
    for row, metric in enumerate(METRICS):
        axes[row, 0].set_ylabel(TITLES[metric])
        for column, architecture in enumerate(ARCHITECTURES):
            axis = axes[row, column]
            label_box(axis, TITLES[architecture])
            for i, ratio in enumerate(ratios):
                line = table[(table["architecture"] == architecture) & (table["ratio"] == ratio)].sort_values("width")
                x = np.array([widths.index(w) for w in line["width"]])
                finite = (line["n_finite"] == line["n_total"]).to_numpy()
                if metric == "mae":
                    centre = np.where(finite, line["mae_mean"], np.nan)
                    spread = np.where(finite, line["mae_std"], np.nan)
                else:
                    centre = np.where(finite, line["slack_loss_gmean"], np.nan)
                    factor = np.where(finite, line["slack_loss_gstd"], np.nan)
                    spread = [centre - centre / factor, centre * factor - centre]
                zorder = 2 + (len(ratios) - i) / len(ratios)
                axis.errorbar(x, centre, yerr=spread, color=COLORS[i], linestyle="none", elinewidth=1.4, capsize=2.0, capthick=1.4, alpha=0.35, zorder=zorder)
                axis.plot(x, centre, color=COLORS[i], marker=MARKERS[i], markersize=3.0, linewidth=1.3, label=f"${_ratio(ratio)}$", zorder=zorder)
                infeasible = finite & (line["n_sat"] < line["n_total"]).to_numpy()
                axis.scatter(x[infeasible], centre[infeasible], marker="x", s=14, color="black", linewidth=0.9, zorder=5)
            axis.grid(True, which="both", alpha=0.25, linewidth=0.4)
        if metric == "slack_loss":
            axes[row, 0].set_yscale("log")
    axes[0, 0].set_xticks(range(len(widths)), [str(w) for w in widths])
    axes[0, 0].xaxis.set_minor_locator(mticker.NullLocator())
    for axis in axes[1]:
        axis.set_xlabel("width")
    for axis in axes.flat:
        axis.relim()
        axis.autoscale_view()
    low, high = axes[1, 0].get_ylim()
    axes[1, 0].set_ylim(low, 10 * high)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    grid_legend(fig, handles, labels, r"$\alpha_\phi/\alpha_\theta:$")
    return fig


def _cell(row: dict, best: bool) -> str:
    value = f"{row['mae_mean']:.3f} ± {row['mae_std']:.3f}"
    if best:
        value = rf"\textbf{{{value}}}"
    n = row["n_total"]
    if row["n_finite"] < n:
        return value + rf"\textsuperscript{{{row['n_finite']}/{n} fin., {row['n_sat']}/{n} sat.}}"
    if row["n_sat"] < n:
        return value + rf"\textsuperscript{{{row['n_sat']}/{n} sat.}}"
    return value


def write_table(table: pd.DataFrame, path: Path) -> None:
    """MAE per width (rows) and learning rate ratio (columns); the best fully feasible cell in bold."""
    ratios = sorted(table["ratio"].unique())
    feasible = table[table["n_sat"] == table["n_total"]]
    best = feasible.loc[feasible["mae_mean"].idxmin()]
    lines = [
        rf"\begin{{tabular}}{{r{'c' * len(ratios)}}}",
        r"\toprule",
        rf"& \multicolumn{{{len(ratios)}}}{{c}}{{$\alpha_\phi/\alpha_\theta$}} \\",
        "$W$ & " + " & ".join(f"${_ratio(r)}$" for r in ratios) + r" \\",
        r"\midrule",
    ]
    for width, row in table.groupby("width"):
        row = row.set_index("ratio")
        lines.append(" & ".join([str(width)] + [_cell(row.loc[r].to_dict(), (width, r) == (best["width"], best["ratio"])) for r in ratios]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def regenerate(output_dir: Path) -> None:
    """Write ``architecture_width_lr_by_metric.pdf`` (:func:`plot`), ``slack_selection_{mlp,siren}.{tex,csv}``,
    ``slack_selection_summary.tex`` (:func:`summary_cells`), ``statistics.csv`` and ``aggregate.csv``.

    Only cells whose seeds are all finite and feasible at the last epoch are candidates for selection.
    """
    child = OmegaConf.load(next(output_dir.glob("jobs/**/.hydra/config.yaml")))
    stats = runs(output_dir, child.optimizer.lr)
    table = cells(stats)
    stats.to_csv(output_dir / "statistics.csv", index=False)
    table.to_csv(output_dir / "aggregate.csv", index=False)
    for architecture, group in table.groupby("architecture"):
        write_table(group, output_dir / f"slack_selection_{architecture}.tex")
        cell_text = group.apply(lambda r: _cell(r.to_dict(), False), axis=1).str.replace(r"\textsuperscript", " ", regex=False)
        group.assign(cell=cell_text).pivot(index="width", columns="ratio", values="cell").rename(columns=_ratio).to_csv(output_dir / f"slack_selection_{architecture}.csv")
    labelled = stats.sort_values(["architecture", "width", "ratio"]).assign(
        slack_label=lambda s: s["architecture"].str.upper(),
        width_label=lambda s: s["width"].astype(str),
        ratio_label=lambda s: [f"${_ratio(r)}$" for r in s["ratio"]],
    )
    index = {"slack_label": r"$\mathcal{S}$", "width_label": "$W$", "ratio_label": r"$\alpha_\phi/\alpha_\theta$"}
    write_cells(summary_cells(labelled, index), output_dir / "slack_selection_summary.tex")
    apply_style(usetex=True)
    save_grid(plot(table), output_dir / "architecture_width_lr_by_metric.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    regenerate(parser.parse_args().output_dir)
