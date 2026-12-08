"""Loss geometry tables, figures and selected configurations from a finished sweep."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from experiments.monotone.loss_geometry.plotting import HINGE, NSV, condition, geometry_label, plot_endpoint_curves, plot_heatmaps
from experiments.monotone.summary import aggregate, save_selection, statistics, summary_cells
from experiments.plotting import SWEEP_METRICS, apply_style, result_cells, save_grid, write_table

BY = ["condition", "geometry", "method.rho"]


def violations(stats: pd.DataFrame) -> pd.DataFrame:
    """Per cell of ``BY``, ``eta_max_violated_{median,min,max}``: the statistics of ``eta_max`` over the finite,
    infeasible seeds, as the paper reports violations, and 0 in a cell whose finite seeds are all feasible."""
    infeasible = stats[stats["finite"] & ~stats["feasible"]]
    reduced = infeasible.groupby(BY)["eta_max"].agg(["median", "min", "max"]).add_prefix("eta_max_violated_")
    cells = stats[BY].drop_duplicates().merge(reduced.reset_index(), on=BY, how="left")
    return cells.fillna({c: 0.0 for c in reduced.columns})


def select(table: pd.DataFrame) -> pd.Series:
    """Most satisfied seeds, then the smallest softness (identity counts as infinite), then the lowest endpoint MAE."""
    return table.sort_values(["n_sat", "sigma", "mae_mean"], ascending=[False, True, True]).iloc[0]


def write_grid_table(table: pd.DataFrame, path: Path) -> None:
    """Tail MAE mean ± std and endpoint satisfied seeds per method, geometry and rho."""
    sigmas = sorted(table["sigma"].unique(), reverse=True)
    rhos = sorted(table["method.rho"].unique())
    lines = [
        "% Cells show tail MAE mean ± SD and endpoint feasible runs / total runs.",
        r"\begingroup",
        r"\scriptsize",
        r"\begin{tabular}{ll" + "c" * len(rhos) + "}",
        r"\toprule",
        rf"Condition & Geometry & \multicolumn{{{len(rhos)}}}{{c}}{{Penalty weight $\rho$}} \\",
        "& & " + " & ".join(f"${r:g}$" for r in rhos) + r" \\",
        r"\midrule",
    ]
    for label in table["condition"].unique():
        lines.append(rf"\multicolumn{{{2 + len(rhos)}}}{{l}}{{\textbf{{{label}}}}} \\")
        for sigma in sigmas:
            cells = table[(table["condition"] == label) & (table["sigma"] == sigma)].set_index("method.rho")
            values = [rf"${cells.loc[r, 'tail_mae_mean']:.3f}\pm{cells.loc[r, 'tail_mae_std']:.3f}\ [{cells.loc[r, 'n_sat']}/{cells.loc[r, 'n_total']}]$" for r in rhos]
            lines.append(" & ".join([label, geometry_label(sigma, True), *values]) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\endgroup"]
    path.write_text("\n".join(lines) + "\n")


def regenerate(output_dir: Path) -> None:
    """Write ``statistics.csv``, ``aggregate.csv``, ``loss_geometry_{heatmaps,endpoint_curves}.pdf``,
    ``loss_geometry_grid.tex``, one sweep table per geometry, ``loss_geometry_softness_table.tex`` and
    ``selection/{nsv,ema,manifest}`` (best NSV, best hinge)."""
    cfg = OmegaConf.load(output_dir / ".hydra" / "config.yaml")
    runs = list(cfg.runs)
    stats = statistics(output_dir)
    stats["condition"] = [condition(k, h) for k, h in zip(stats["key"], stats["method.half_life"])]
    ranked = stats.assign(rank=stats["key"].map(runs.index)).sort_values(["rank", "method.half_life"])
    order = list(ranked["condition"].unique())
    table = aggregate(stats, BY).merge(violations(stats), on=BY)
    table["sigma"] = table["geometry"].str.removeprefix("sigma_").astype(float)
    table["order"] = table["condition"].map(order.index)
    table = table.sort_values(["order", "sigma", "method.rho"], ascending=[True, False, True])
    manifest = []
    for name, conditions in (("nsv", list(NSV.values())), ("ema", [HINGE])):
        point = select(table[table["condition"].isin(conditions)])
        source = save_selection(output_dir, stats, point, BY, output_dir / "selection" / f"{name}.yaml")
        manifest.append({"name": name, **point[BY + ["n_sat", "n_total", "mae_mean", "mae_std"]].to_dict(), "source": source.relative_to(output_dir)})
    selected = {tuple(m[k] for k in BY) for m in manifest}
    rows = [
        r | {
            "method": r["condition"],
            "method_label": r["condition"],
            "inner": r["geometry"],
            "inner_label": r"$\infty$" if np.isinf(r["sigma"]) else f"${r['sigma']:g}$",
            "selected": tuple(r[k] for k in BY) in selected,
        }
        for r in table.to_dict("records")
    ]
    sigma = stats["geometry"].str.removeprefix("sigma_").astype(float)
    labelled = stats.assign(
        sigma=sigma,
        order=stats["condition"].map(order.index),
        sigma_label=[r"$\infty$" if np.isinf(s) else f"${s:g}$" for s in sigma],
        rho_label=[f"${r:g}$" for r in stats["method.rho"]],
    ).sort_values(["order", "sigma", "method.rho"], ascending=[True, False, True])
    index = {"condition": "Method", "sigma_label": r"$\sigma$", "rho_label": r"$\rho$"}
    write_table(summary_cells(labelled, index), output_dir / "loss_geometry_softness_table.tex")
    for geometry, group in table.groupby("geometry", sort=False):
        per_geometry = [r | {"setting": rf"$\rho={r['method.rho']:g}$"} for r in rows if r["geometry"] == geometry]
        write_table(result_cells(per_geometry, {"method_label": "Method", "setting": "Setting"}, SWEEP_METRICS), output_dir / f"loss_geometry_{geometry}_table.tex")
    write_grid_table(table, output_dir / "loss_geometry_grid.tex")
    apply_style()
    plot_heatmaps(table).savefig(output_dir / "loss_geometry_heatmaps.pdf", bbox_inches="tight")
    apply_style(usetex=True)
    save_grid(plot_endpoint_curves(table), output_dir / "loss_geometry_endpoint_curves.pdf")
    stats.to_csv(output_dir / "statistics.csv", index=False)
    table.to_csv(output_dir / "aggregate.csv", index=False)
    pd.DataFrame(manifest).to_csv(output_dir / "selection" / "manifest.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    regenerate(parser.parse_args().output_dir)
