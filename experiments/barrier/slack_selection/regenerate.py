"""Statistics, aggregates and figure of a finished barrier slack selection sweep."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.stats import gmean, gstd

from experiments.monotone.loss_geometry.plotting import COLORS, MARKERS
from experiments.plotting import FIGURE_SCALE, TEXT_WIDTH, apply_style, grid_legend, label_box, panel_grid, save_grid, write_table
from experiments.sweep import collect

KEYS = ("init", "unsafe", "nagumo")
CELL = ["architecture", "width", "ratio"]
STATISTICS = ("min_c", "slack_loss", *(f"min_c_{k}" for k in KEYS), "time")
ARCHITECTURES = ("tanh", "siren")
LABELS = {"tanh": r"$\tanh$-MLP", "siren": "SIREN"}
METRICS = ("min_c", "slack_loss")
WIDTH = 0.75 * FIGURE_SCALE * TEXT_WIDTH
TITLES = {
    "min_c": r"$c^\theta_{\min}$",
    "slack_loss": r"$\mathcal{L}_{\mathrm{slack}}(\theta,\phi)$",
    "tanh": r"$\mathcal{S}=\mathrm{MLP}$",
    "siren": r"$\mathcal{S}=\mathrm{SIREN}$",
}


def run_statistics(run_dir: Path, key: str) -> dict:
    """Endpoint statistics of one run; all ``nan`` when its loss is not finite at some epoch.

    ``min_c`` (``eval-min-c``, feasible when ``>= 0``) and its per constraint parts ``min_c_<key>`` are read at
    the last epoch, which is always evaluated; ``slack_loss`` is the slack loss summed over the constraints for
    the ``nsv`` run and ``nan`` for runs without a slack; ``time`` is the total training time in seconds.
    """
    metrics = pd.read_csv(run_dir / "metrics.csv")
    end = metrics.iloc[-1]
    if not np.isfinite(metrics["total"]).all():
        return {"finite": False, "feasible": False} | dict.fromkeys(STATISTICS, np.nan)
    return {
        "finite": True,
        "feasible": end["eval-min-c"] >= 0,
        "min_c": end["eval-min-c"],
        "slack_loss": sum(end[f"slack-{k}"] for k in KEYS) if key == "nsv" else np.nan,
        **{f"min_c_{k}": end[f"eval-{k}-min-c"] for k in KEYS},
        "time": end["time"],
    }


def statistics(output_dir: Path, primary_lr: float) -> pd.DataFrame:
    """:func:`run_statistics` of every child run with its key, seed, slack architecture, width and slack to
    primary learning rate ratio (``nan`` for runs without a slack)."""
    children = collect(output_dir)
    stats = pd.concat([children, pd.DataFrame([run_statistics(d, k) for d, k in zip(children["run_dir"], children["key"])])], axis=1)
    nsv = stats["key"] == "nsv"
    stats.loc[nsv, "architecture"] = stats.loc[nsv, "slack"].str.split("_").str[0]
    stats.loc[nsv, "width"] = stats.loc[nsv, "slack"].str.split("_").str[1].astype(int)
    stats["ratio"] = stats["method.slack_lr"] / primary_lr
    return stats


def aggregate(stats: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Per group: ``n_sat``, ``n_total``, ``n_finite``, mean, std, median, min and max of the statistics and the
    geometric mean and std of the slack loss."""
    groups = stats.groupby(by, sort=True, dropna=False)
    out = groups.agg(n_sat=("feasible", "sum"), n_total=("feasible", "size"), n_finite=("finite", "sum"))
    for name in STATISTICS:
        for reduction in ("mean", "std", "median", "min", "max"):
            out[f"{name}_{reduction}"] = groups[name].agg(reduction)
    for reduction in (gmean, gstd):
        out[f"slack_loss_{reduction.__name__}"] = groups["slack_loss"].agg(reduction)
    return out.reset_index()


def write_grid(table: pd.DataFrame, stats: pd.DataFrame, path: Path) -> None:
    r"""Satisfied seeds per slack architecture, width and learning rate ratio of the :func:`aggregate` ``table``,
    marked ``$^\dagger$`` where a seed diverged, and the minimum training time over the finite NSV runs ``stats``
    of each architecture and width, as TeX.

    The time barely depends on the ratio, so one minimum per row suffices; the minimum estimates the cost of a run
    best, since contention among parallel workers only ever adds to the wall-clock time.
    """
    cells = table.assign(cell=[f"{s}/{t}" + (r"$^\dagger$" if f < t else "") for s, t, f in zip(table["n_sat"], table["n_total"], table["n_finite"])])
    grid = cells.pivot(index=["architecture", "width"], columns="ratio", values="cell")
    grid["time"] = stats.groupby(["architecture", "width"])["time"].min().map(lambda t: f"{t:.0f}")
    grid = grid.reindex(ARCHITECTURES, level="architecture").rename(index=LABELS, level="architecture")
    grid.index.names = [r"$s^\phi$", r"$W$"]
    grid.columns = pd.MultiIndex.from_tuples([(r"$\alpha_\phi/\alpha_\theta$", f"${_ratio(r)}$") for r in grid.columns[:-1]] + [("", "Time (s)")])
    write_table(grid, path)


def _ratio(value: float) -> str:
    return f"1/{1 / value:g}" if value < 1 else f"{value:g}"


def plot(table: pd.DataFrame, eps: float) -> plt.Figure:
    """Worst constraint minimum (top row) and slack loss (bottom row) over width, per slack architecture (column) and
    learning rate ratio.

    A :func:`panel_grid` of width ``WIDTH``; the panels of a metric share their y axis. Curves are over cells whose
    seeds are all finite: medians with min and max error bars for the worst constraint minimum, which marks zero and
    the margin ``eps``, and geometric means with error bars at one geometric std for the slack loss.
    """
    ratios = sorted(table["ratio"].unique())
    widths = sorted(table["width"].unique())
    fig, axes = panel_grid(WIDTH)
    curves = {axis: [] for axis in axes.flat}
    for row, metric in enumerate(METRICS):
        axes[row, 0].set_ylabel(TITLES[metric])
        for column, architecture in enumerate(ARCHITECTURES):
            axis = axes[row, column]
            label_box(axis, TITLES[architecture])
            for i, ratio in enumerate(ratios):
                line = table[(table["architecture"] == architecture) & (table["ratio"] == ratio)].sort_values("width")
                x = np.array([widths.index(w) for w in line["width"]])
                finite = (line["n_finite"] == line["n_total"]).to_numpy()
                if metric == "min_c":
                    centre = np.where(finite, line["min_c_median"], np.nan)
                    spread = [centre - np.where(finite, line["min_c_min"], np.nan), np.where(finite, line["min_c_max"], np.nan) - centre]
                else:
                    centre = np.where(finite, line["slack_loss_gmean"], np.nan)
                    factor = np.where(finite, line["slack_loss_gstd"], np.nan)
                    spread = [centre - centre / factor, centre * factor - centre]
                zorder = 2 + (len(ratios) - i) / len(ratios)
                axis.errorbar(x, centre, yerr=spread, color=COLORS[i], linestyle="none", elinewidth=1.4, capsize=2.0, capthick=1.4, alpha=0.35, zorder=zorder)
                axis.plot(x, centre, color=COLORS[i], marker=MARKERS[i], markersize=3.0, linewidth=1.3, label=f"${_ratio(ratio)}$", zorder=zorder)
                curves[axis].append(np.column_stack([x, centre]))
            if metric == "min_c":
                axis.axhline(0.0, color="0.3", linestyle="--", linewidth=0.8, zorder=1)
                axis.axhline(eps, color="#D62728", linestyle=":", linewidth=1.0, zorder=1)
            axis.grid(True, which="both", alpha=0.25, linewidth=0.4)
        if metric == "slack_loss":
            axes[row, 0].set_yscale("log")
    axes[0, 0].set_xticks(range(len(widths)), [str(w) for w in widths])
    axes[0, 0].xaxis.set_minor_locator(mticker.NullLocator())
    for axis in axes[1]:
        axis.set_xlabel("width")
    for axis, points in curves.items():
        points = np.concatenate(points)
        axis.ignore_existing_data_limits = True
        axis.update_datalim(points[np.isfinite(points).all(axis=1)])
    for axis in axes.flat:
        axis.autoscale_view()
    low, high = axes[0, 0].get_ylim()
    axes[0, 0].set_ylim(low, high + (high - low) / 3)
    low, high = axes[1, 0].get_ylim()
    axes[1, 0].set_ylim(low, 10 * high)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    grid_legend(fig, handles, labels, r"$\alpha_\phi/\alpha_\theta:$")
    return fig


def regenerate(output_dir: Path) -> None:
    """Write ``statistics.csv`` (one row per run), ``aggregate.csv`` (per architecture, width and learning
    rate ratio of the NSV runs), ``feasibility.tex`` (:func:`write_grid`), ``penalty.csv`` (over the penalty
    seeds) and ``architecture_width_lr.pdf``."""
    child = OmegaConf.load(next(output_dir.glob("jobs/**/.hydra/config.yaml")))
    stats = statistics(output_dir, child.optimizer.lr)
    stats.to_csv(output_dir / "statistics.csv", index=False)
    nsv = stats[stats["key"] == "nsv"].astype({"width": int})
    table = aggregate(nsv, CELL)
    table.to_csv(output_dir / "aggregate.csv", index=False)
    write_grid(table, nsv, output_dir / "feasibility.tex")
    aggregate(stats[stats["key"] == "pen"], ["key"]).to_csv(output_dir / "penalty.csv", index=False)
    eps, = set(child.method.eps.values())
    apply_style(usetex=True)
    save_grid(plot(table, eps), output_dir / "architecture_width_lr.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    regenerate(parser.parse_args().output_dir)
