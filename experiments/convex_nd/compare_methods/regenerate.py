"""Tables and figures of a finished convex method comparison."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from experiments.convex_nd.load import load_run
from experiments.convex_nd.problem import hessian_eigenvalues
from experiments.plotting import FIGURE_SCALE, ROW_WIDTH_DOUBLE_COLUMN, TEXT_WIDTH, apply_style, mean_std, median_range, write_table
from experiments.sweep import collect

VIOLATIONS = {"eval-eig": r"$\eta_\text{rate}$", "eval-eig-cond": r"$\eta_\text{mean}$", "eval-eig-max": r"$\eta_\text{max}$"}
LABELS = {"baseline": "Unconstrained", "pen": "Penalty", "nsv": "Neural slack ($H^0$)", "nsv-h1": "Neural slack ($H^1$)", "icnn": "ICNN"}
COLORS = {"baseline": "#474747", "pen": "#9e9e9e", "nsv": "#00B945", "nsv-h1": "#845B97", "icnn": "#0C5DA5"}
MARKERS = {"baseline": "o", "pen": "s", "nsv": "^", "nsv-h1": "D", "icnn": "P"}
LINESTYLES = {"baseline": "--", "pen": "-", "nsv": "-", "nsv-h1": "-", "icnn": "-"}
REFERENCES = ("baseline", "icnn")


def per_seed(output_dir: Path, runs: dict) -> pd.DataFrame:
    """One row per run: the last metrics row, the Monte Carlo violations and the method variant, in the
    order of ``runs``.

    The variant is the run key followed by its sweep values other than the dimension. The conditional
    shortfall ``eval-eig-cond`` is the mean shortfall over violating points, NaN for a feasible run.
    """
    rows = []
    for child in collect(output_dir).to_dict("records"):
        metrics = pd.read_csv(child["run_dir"] / "metrics.csv")
        violations = pd.read_csv(child["run_dir"] / "violations.csv").iloc[0]
        cond = violations["eval-eig-mean"] / violations["eval-eig"] if violations["eval-eig"] > 0 else np.nan
        extra = {k: child[k] for k in runs[child["key"]]["sweep"] if k != "problem.dim"}
        label = LABELS[child["key"]] + "".join(f", {k.rsplit('.', 1)[-1]}={v:g}" for k, v in extra.items())
        rows.append(child | metrics.iloc[-1].to_dict() | violations.to_dict() | {"eval-eig-cond": cond, "dim": child["problem.dim"], "method": label, "color": COLORS[child["key"]]})
    return pd.DataFrame(rows).sort_values("key", key=lambda keys: keys.map(list(runs).index), kind="stable")


def write_summary(frame: pd.DataFrame, path: Path) -> None:
    """Satisfied seeds, ``mean ± std`` of ``mae`` over all seeds, ``median [min, max]`` of the violations
    over the infeasible seeds and the minimum training time over all seeds per dimension and method, as CSV
    and as TeX with one group of rows per dimension.

    The minimum estimates the cost of a run best, since contention only ever adds to the wall-clock time."""
    rows, cells = [], []
    for (dim, method), group in frame.sort_values("dim", kind="stable").groupby(["dim", "method"], sort=False):
        infeasible = group[group["eval-eig"] != 0]
        n_sat = (group["eval-eig"] == 0).sum()
        stats = {f"mae_{stat}": group["mae"].agg(stat) for stat in ("mean", "std")}
        stats |= {f"{column}_{stat}": infeasible[column].agg(stat) for column in VIOLATIONS for stat in ("median", "min", "max")}
        stats |= {"time_min": group["time"].min()}
        rows.append({"dim": dim, "method": method, "n_sat": n_sat, "n_total": len(group)} | stats)
        cells.append(
            {r"$N_\text{sat}/N_\text{tot}$": f"{n_sat}/{len(group)}", r"$\delta_\text{mae}$": mean_std(group["mae"], minus="−")}
            | {header: median_range(infeasible[column], minus="−") if len(infeasible) else np.nan for column, header in VIOLATIONS.items()}
            | {"Time": f"{group['time'].min() / 60:.1f}"}
        )
    pd.DataFrame(rows).to_csv(path.with_suffix(".csv"), index=False)
    index = pd.MultiIndex.from_tuples([(row["dim"], row["method"]) for row in rows], names=["$d$", "Method"])
    write_table(pd.DataFrame(cells, index=index), path.with_suffix(".tex"))


def plot_vs_dim(frame: pd.DataFrame, panels: list[tuple[str, str, str, str, str]], figsize) -> plt.Figure:
    """Seed mean over dimension per method, with a std (``'std'``) or min to max (``'minmax'``) band."""
    fig, axes = plt.subplots(1, len(panels), figsize=figsize, constrained_layout=True, squeeze=False)
    for ax, (column, title, scale, band, marker) in zip(axes[0], panels):
        for method, group in frame.groupby("method", sort=False):
            stats = group.groupby("dim")[column].agg(["mean", "std", "min", "max"])
            lower, upper = (stats["min"], stats["max"]) if band == "minmax" else ((stats["mean"] - stats["std"]).clip(lower=0), stats["mean"] + stats["std"])
            color = group["color"].iloc[0]
            ax.fill_between(stats.index, lower, upper, color=color, alpha=0.18, linewidth=0)
            ax.plot(stats.index, stats["mean"], color=color, marker=marker, markersize=4, linewidth=1.4, label=method)
        if scale == "symlog":
            ax.set_yscale("symlog", linthresh=1e-9)
            ax.set_ylim(bottom=0)
        ax.set_xticks(sorted(frame["dim"].unique()))
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.grid(True, which="both", alpha=0.3, linewidth=0.5)
        ax.set_xlabel(r"$d$")
        ax.set_ylabel(title)
    axes[0, 0].legend(loc="best", fontsize=6)
    return fig


def plot_strip(frame: pd.DataFrame, num_samples: int) -> plt.Figure:
    """Over dimension per method: ``mae`` (seed mean with std error bars), the fraction of infeasible seeds, and
    the violation rate, mean and max shortfall over the infeasible seeds (median with min to max error bars).

    The infeasible fraction ``1 - n_sat/N`` estimates the probability that a seed ends infeasible, so lower is
    better in every panel, and ``N`` times it is the number of seeds behind each violation statistic. Where every seed is feasible the statistic is zero, drawn
    on its own labelled level a decade below the log range. The unconstrained baseline and the ICNN are only
    accuracy references: one violates on most of the domain at every ``d``, the other is feasible by
    construction, so on the violation panels they would show a constant. The dotted grid line marks a single
    violating point among the ``num_samples`` evaluation points, the smallest nonzero rate.
    """
    soft = frame[~frame["key"].isin(REFERENCES)]
    num_seeds = frame.groupby(["dim", "method"]).size().max()
    shown = soft[soft["eval-eig"] > 0]
    columns = {"rate": "eval-eig", "mean": "eval-eig-cond", "max": "eval-eig-max"}
    zeros = {name: 10.0 ** np.floor(np.log10(shown[column].min() / 3)) for name, column in columns.items()}
    fig, (mae, sat, *violations) = plt.subplots(1, 5, figsize=(FIGURE_SCALE * TEXT_WIDTH, FIGURE_SCALE * 1.35), constrained_layout=True)
    rate = violations[0]
    line = {"markersize": 3.5, "linewidth": 1.3, "elinewidth": 0.8, "capsize": 1.5}
    for method, group in frame.groupby("method", sort=False):
        key = group["key"].iloc[0]
        color, marker, linestyle = group["color"].iloc[0], MARKERS[key], LINESTYLES[key]
        stats = group.groupby("dim")["mae"].agg(["mean", "std"])
        mae.errorbar(stats.index, stats["mean"], yerr=stats["std"], color=color, linestyle=linestyle, marker=marker, label=method, **line)
        if key in REFERENCES:
            continue
        infeasible_fraction = group.groupby("dim")["eval-eig"].agg(lambda r: (r > 0).mean())
        sat.plot(infeasible_fraction.index, infeasible_fraction, color=color, linestyle=linestyle, marker=marker, markersize=3.5, linewidth=1.3)
        infeasible = group[group["eval-eig"] > 0]
        for ax, (name, column) in zip(violations, columns.items()):
            stats = (infeasible[column].groupby(infeasible["dim"]).agg(["median", "min", "max"])
                     .reindex(sorted(group["dim"].unique()), fill_value=zeros[name]))
            yerr = (stats["median"] - stats["min"], stats["max"] - stats["median"])
            ax.errorbar(stats.index, stats["median"], yerr=yerr, color=color, linestyle=linestyle, marker=marker, **line)
    sat.set_ylim(-0.08, 1.08)
    sat.set_yticks(np.arange(num_seeds + 1) / num_seeds)
    sat.yaxis.set_minor_locator(mticker.NullLocator())
    for ax, (name, column) in zip(violations, columns.items()):
        zero, top = zeros[name], 3 * shown[column].max()
        ax.set_yscale("log")
        ax.set_ylim(zero / 2, top)
        decades = 10.0 ** np.arange(np.log10(zero) + 1, np.floor(np.log10(top)) + 1)
        ax.set_yticks([zero, *decades], ["$0$", *(rf"$10^{{{round(np.log10(t))}}}$" for t in decades)])
        ax.yaxis.set_minor_locator(mticker.NullLocator())
    for ax, title in zip((mae, sat, *violations), (r"$\delta_\text{mae}$", r"$N_\text{viol}/N_\text{tot}$", r"$\eta_\text{rate}$", r"$\eta_\text{mean}$", r"$\eta_\text{max}$")):
        ax.set_title(title)
        ax.set_xlabel(r"$d$")
        ax.set_xticks(sorted(frame["dim"].unique()))
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.grid(True, which="both", alpha=0.25, linewidth=0.4)
        ax.set_box_aspect(1)
    for tick in rate.yaxis.get_major_ticks():
        if np.isclose(tick.get_loc(), 1 / num_samples):
            tick.gridline.set_linestyle(":")
    fig.legend(*mae.get_legend_handles_labels(), loc="outside lower center", ncol=frame["method"].nunique(), frameon=False)
    return fig


def eigenvalue_minima(frame: pd.DataFrame, num_samples: int, chunk_size: int) -> pd.DataFrame:
    """Per run the minimum Hessian eigenvalue of the model and of the target (in float64, since
    ``mu`` is below float32 round off, so on the CPU) and the minimum slack, over scrambled Sobol points of ``[-1, 1]^d``."""
    rows = []
    for row in frame.to_dict("records"):
        cfg, target, _, model, method = load_run(row["run_dir"])
        target = target.double()
        engine = torch.quasirandom.SobolEngine(row["dim"], scramble=True, seed=0)
        minima = {"min_eig": float("inf"), "min_target_eig": float("inf"), "min_slack": float("nan")}
        for start in range(0, num_samples, chunk_size):
            x = 2.0 * engine.draw(chunk_size) - 1.0
            minima["min_eig"] = min(minima["min_eig"], float(hessian_eigenvalues(model, x.to(cfg.device).requires_grad_()).min()))
            minima["min_target_eig"] = min(minima["min_target_eig"], float(hessian_eigenvalues(target, x.double().requires_grad_()).min()))
            if hasattr(method, "slack_net"):
                with torch.no_grad():
                    slack = float(method.slack_net(x.to(cfg.device)).min())
                minima["min_slack"] = slack if start == 0 else min(minima["min_slack"], slack)
        rows.append({k: row[k] for k in ("dim", "method", "seed")} | minima)
    return pd.DataFrame(rows)


def plot_surfaces(run_dir: Path, grid_n: int = 60) -> plt.Figure:
    """In one row on ``[-1, 1]^2``: target and fit, then the smallest Hessian eigenvalue of the fit and the slack
    ``s^phi`` (the slack net output plus ``eps``) that it is matched to.

    Each pair of panels shares its z range and colour scale.
    """
    cfg, target, _, model, method = load_run(run_dir)
    xs = torch.linspace(-1.0, 1.0, grid_n)
    x1, x2 = torch.meshgrid(xs, xs, indexing="ij")
    grid = torch.stack([x1.flatten(), x2.flatten()], dim=-1)
    on_device = grid.to(cfg.device)
    with torch.no_grad():
        slack = cfg.method.eps.eig + method.slack_net(on_device).cpu().reshape(grid_n, grid_n, -1)
        pairs = [[("Target $f$", target(grid)), (r"Fitted $f^\theta$", model(on_device).cpu())]]
    eig = hessian_eigenvalues(model, on_device.clone().requires_grad_()).detach().cpu().reshape(grid_n, grid_n, -1)
    pairs.append([(r"$\operatorname{eig}_{\min} \nabla^2 f^\theta$", eig[..., 0]), (r"$s^\phi$", slack[..., 0])])
    num_panels = 2 * len(pairs)
    fig = plt.figure(figsize=(FIGURE_SCALE * TEXT_WIDTH * num_panels / 4, FIGURE_SCALE * 1.7))
    for p, pair in enumerate(pairs):
        values = [z.reshape(grid_n, grid_n).numpy() for _, z in pair]
        low, high = min(v.min() for v in values), max(v.max() for v in values)
        for c, ((title, _), z) in enumerate(zip(pair, values)):
            ax = fig.add_subplot(1, num_panels, 2 * p + c + 1, projection="3d")
            ax.plot_surface(x1.numpy(), x2.numpy(), z, cmap="viridis", vmin=low, vmax=high, linewidth=0, antialiased=True, rcount=grid_n, ccount=grid_n)
            ax.set_zlim(low, high)
            ax.set_title(title)
            ax.set_xlabel(r"$x_1$", labelpad=-6)
            ax.set_ylabel(r"$x_2$", labelpad=-6)
            ax.set_xticks([-1, 0, 1])
            ax.set_yticks([-1, 0, 1])
            ax.zaxis.set_major_locator(mticker.MaxNLocator(3))
            for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
                axis.set_minor_locator(mticker.NullLocator())
            ax.tick_params(axis="x", pad=-3)
            ax.tick_params(axis="y", pad=-3)
            ax.tick_params(axis="z", pad=2)
            ax.grid(False)
            ax.set_box_aspect((1, 1, 0.6))
    fig.subplots_adjust(wspace=0.4)
    return fig


def plot_training(frame: pd.DataFrame) -> plt.Figure:
    """Data loss, weighted constraint term, MAE and total loss over training of the first seed of every method.

    Evaluation metrics are only logged every ``eval_every`` epochs, so each curve skips its empty rows.
    """
    columns = ["data", "constraint", "mae", "total"]
    fig, axes = plt.subplots(1, len(columns), figsize=(ROW_WIDTH_DOUBLE_COLUMN, 2.0), constrained_layout=True)
    for row in frame.sort_values("seed", kind="stable").groupby("method", sort=False).head(1).to_dict("records"):
        metrics = pd.read_csv(row["run_dir"] / "metrics.csv").rename(columns={"hinge-eig": "constraint", "nsv-eig": "constraint"})
        for ax, column in zip(axes, columns):
            if column in metrics:
                values = metrics[["epoch", column]].dropna()
                ax.plot(values["epoch"], values[column], color=row["color"], label=row["method"])
    for ax, column in zip(axes, columns):
        ax.set_yscale("log")
        ax.set_xlabel("Epoch")
        ax.set_title(column)
    axes[0].legend(fontsize=6)
    return fig


def regenerate(output_dir: Path) -> None:
    """Write ``summary_per_seed.csv``, ``summary_aggregated.{csv,tex}``, ``metrics_vs_dim_{mae,eta_mean,eta_max,compound}.pdf``,
    ``metrics_over_training_d<d>.pdf``, ``eigvals.csv`` and ``surfaces_d2_<surface_method>_seed<seed>.pdf`` per
    ``d = 2`` run of the surface method; the paper picks its seed among these files."""
    cfg = OmegaConf.load(output_dir / ".hydra" / "config.yaml")
    runs = OmegaConf.to_container(cfg.runs, resolve=True)
    frame = per_seed(output_dir, runs)
    frame.drop(columns="color").to_csv(output_dir / "summary_per_seed.csv", index=False)
    write_summary(frame, output_dir / "summary_aggregated")
    apply_style(usetex=True)
    panels = {
        "mae": ("mae", r"$\delta_\text{mae}$", "linear", "std", "o"),
        "eta_mean": ("eval-eig-cond", r"$\eta_\text{mean}$", "symlog", "std", "s"),
        "eta_max": ("eval-eig-max", r"$\eta_\text{max}$", "symlog", "minmax", "^"),
    }
    for suffix, panel in panels.items():
        plot_vs_dim(frame, [panel], (3.4, 2.6)).savefig(output_dir / f"metrics_vs_dim_{suffix}.pdf", bbox_inches="tight")
    num_samples = OmegaConf.load(Path(frame["run_dir"].iloc[0]) / ".hydra" / "config.yaml").estimate_violations.num_samples
    plot_strip(frame, num_samples).savefig(output_dir / "metrics_vs_dim_compound.pdf", bbox_inches="tight")
    for dim, group in frame.groupby("dim"):
        plot_training(group).savefig(output_dir / f"metrics_over_training_d{dim}.pdf", bbox_inches="tight")
    plt.close("all")
    eigenvalue_minima(frame, 100_000, 1_000).to_csv(output_dir / "eigvals.csv", index=False)
    for row in frame[(frame["key"] == cfg.surface_method) & (frame["dim"] == 2)].to_dict("records"):
        plot_surfaces(row["run_dir"]).savefig(output_dir / f"surfaces_d2_{cfg.surface_method}_seed{row['seed']}.pdf", bbox_inches="tight")
        plt.close("all")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    regenerate(parser.parse_args().output_dir)
