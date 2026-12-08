"""EMA half life table and figure from a finished sweep."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.monotone.summary import aggregate, save_selection, statistics
from experiments.plotting import ROW_WIDTH_DOUBLE_COLUMN, apply_style, tabular_lines

RUN_RHO = 1000.0
SETTINGS = (
    ("_identity", 10.0, "$10$", r"$\sigma=\infty$"),
    ("_weak", 10.0, "$10$", r"$\sigma=0.01$"),
    ("_identity", 100.0, "$10^2$", r"$\sigma=\infty$"),
    ("_weak", 100.0, "$10^2$", r"$\sigma=0.01$"),
    ("_identity", 1000.0, "$10^3$", r"$\sigma=\infty$"),
    ("", 1000.0, "$10^3$", r"$\sigma=0.01$"),
)


def _setting(half_life: float) -> str:
    if half_life == 0:
        return r"$h=0$ (exact slack)"
    if np.isinf(half_life):
        return r"$h=\infty$ (fixed slack)"
    return rf"$h={half_life:g}$"


def write_comparison(stats: pd.DataFrame, path: Path) -> None:
    """Satisfied seeds and endpoint MAE (mean ± std) of every EMA half life, one column pair per slack error and one
    block of rows per weight of ``SETTINGS``."""
    rho = stats["method.rho"].fillna(RUN_RHO) if "method.rho" in stats else pd.Series(RUN_RHO, index=stats.index)
    cells = {}
    for suffix, weight, rho_label, sigma in SETTINGS:
        runs = stats[rho == weight]
        ema = aggregate(runs[runs["key"] == f"ema{suffix}"], ["method.half_life"]).sort_values("method.half_life")
        for r in ema.to_dict("records"):
            row = cells.setdefault((rho_label, _setting(r["method.half_life"])), {})
            row[(sigma, r"$N_\text{sat}/N_\text{tot}$")] = f"{int(r['n_sat'])}/{int(r['n_total'])}"
            row[(sigma, r"$\delta_\text{mae}$")] = f"{r['mae_mean']:.3f} ± {r['mae_std']:.3f}"
    frame = pd.DataFrame.from_dict(cells, orient="index")
    frame.index = pd.MultiIndex.from_tuples(frame.index, names=[r"$\rho$", ""])
    frame.columns = pd.MultiIndex.from_tuples(frame.columns)
    path.write_text("\n".join(tabular_lines(frame)) + "\n")


def plot(ema: pd.DataFrame) -> plt.Figure:
    """Endpoint MAE (mean and std) and satisfied seeds over the half life."""
    x = np.arange(len(ema))
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(0.72 * ROW_WIDTH_DOUBLE_COLUMN, 4.1), sharex=True, constrained_layout=True)
    mae = ema["mae_mean"].where(ema["n_finite"] == ema["n_total"])
    top.errorbar(x, mae, yerr=ema["mae_std"], color="#1965B0", marker="o", markersize=4, capsize=2.5)
    top.set_ylabel("Final MAE")
    bottom.plot(x, ema["n_sat"], color="#1965B0", marker="o", markersize=4)
    bottom.set_ylabel("Feasible runs")
    bottom.set_yticks(range(int(ema["n_total"].max()) + 1))
    bottom.set_xticks(x, [r"$\infty$" if np.isinf(h) else f"{h:g}" for h in ema["method.half_life"]])
    bottom.set_xlabel(r"Half life $h$")
    return fig


def regenerate(output_dir: Path) -> None:
    """Write ``ema_sweep_table.tex`` (:func:`write_comparison`), and for the slack error at sigma = 0.01
    ``ema_sweep.pdf``, ``statistics.csv``, ``aggregate.csv`` and ``selection/{ema.yaml,manifest.csv}``: among
    finite half lives ``h > 0`` with every seed feasible, the lowest endpoint MAE, then the smaller half life."""
    stats = statistics(output_dir)
    ema = aggregate(stats[stats["key"] == "ema"], ["method.half_life"]).sort_values("method.half_life")
    write_comparison(stats, output_dir / "ema_sweep_table.tex")
    apply_style()
    plot(ema).savefig(output_dir / "ema_sweep.pdf", bbox_inches="tight")
    candidates = ema[(ema["method.half_life"] > 0) & np.isfinite(ema["method.half_life"]) & (ema["n_sat"] == ema["n_total"])]
    point = candidates.sort_values(["mae_mean", "method.half_life"]).iloc[0]
    source = save_selection(output_dir, stats[stats["key"] == "ema"], point, ["method.half_life"], output_dir / "selection" / "ema.yaml")
    manifest = point[["method.half_life", "n_sat", "n_total", "mae_mean", "mae_std"]].to_dict() | {"source": source.relative_to(output_dir)}
    pd.DataFrame([manifest]).to_csv(output_dir / "selection" / "manifest.csv", index=False)
    stats.to_csv(output_dir / "statistics.csv", index=False)
    ema.to_csv(output_dir / "aggregate.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    regenerate(parser.parse_args().output_dir)
