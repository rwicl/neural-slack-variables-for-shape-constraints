"""Side-by-side split-zoom comparison of f^theta and its derivative for one seed of a monotone evaluation.

Usage: ``comparison.py <dir>`` for an evaluation directory of ``experiment.py``; writes
``comparison_split_zoom_double_column.{pdf,png}`` to ``<dir>``.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.ticker import FixedLocator
from omegaconf import OmegaConf

from experiments.monotone.run import build
from experiments.plotting import ROW_WIDTH_DOUBLE_COLUMN, ROW_WIDTH_SINGLE_COLUMN, apply_style

LINEWIDTH = 1.5
STYLES = {
    "data": {"color": "magenta", "zorder": 1, "legend_rank": 0, "label": r"$\mathcal{D}$"},
    "nsv": {"color": "#00B945", "linestyle": "-", "linewidth": LINEWIDTH, "alpha": 1.0, "zorder": 5, "legend_rank": 1.2, "label": "Neural slack"},
    "pen": {"color": "#9e9e9e", "linestyle": "-", "linewidth": LINEWIDTH, "alpha": 1.0, "zorder": 4, "legend_rank": 2, "label": "Penalty"},
    "cmnn": {"color": "#0C5DA5", "linestyle": "-", "linewidth": LINEWIDTH, "alpha": 1.0, "zorder": 3, "legend_rank": 3, "label": "CMNN"},
    "slack_net": {"color": "#FF9500", "linestyle": (0, (5, 5)), "linewidth": LINEWIDTH, "alpha": 1.0, "zorder": 6, "legend_rank": 10.5, "label": r"$s^\phi$ (Neural slack)"},
    "constraint_line": {"color": "#FF0000", "linestyle": "-", "linewidth": 0.6, "alpha": 1.0, "zorder": 0},
}
METHODS = ["nsv", "pen", "cmnn"]
SEED = 99
ZOOM_X = (0.25, 0.75)
FIGSIZE = (1.5 * ROW_WIDTH_SINGLE_COLUMN, 2.0)


def load(run_dir: Path):
    cfg = OmegaConf.load(run_dir / ".hydra" / "config.yaml")
    cfg.device = "cpu"
    problem, model, method = build(cfg)
    model.load_state_dict(torch.load(run_dir / "model.pt", weights_only=True))
    model.eval()
    if hasattr(method, "slack_net"):
        method.slack_net.load_state_dict(torch.load(run_dir / "slack_net.pt", weights_only=True))
    return problem, model, method


def apply_legend_order(ax: plt.Axes) -> None:
    legend = ax.get_legend()
    loc, prop = legend._loc, legend.prop
    frame = legend.get_frame()
    framealpha, facecolor, edgecolor, linewidth = frame.get_alpha(), frame.get_facecolor(), frame.get_edgecolor(), frame.get_linewidth()
    entries = []
    for handle, label in zip(*ax.get_legend_handles_labels()):
        suffix = label.split(" -- ", 1)[-1].strip().upper()
        rank = next((s["legend_rank"] for k, s in STYLES.items() if suffix in (k.upper(), s.get("label", "").upper())), 1000)
        entries.append((rank, handle, label))
    entries.sort(key=lambda e: (e[0], e[2]))
    ax.legend([h for _, h, _ in entries], [l for _, _, l in entries], loc=loc, framealpha=framealpha, fancybox=True,frameon=legend.get_frame_on(), prop=prop)
    new_frame = ax.get_legend().get_frame()
    new_frame.set_facecolor(facecolor)
    new_frame.set_alpha(framealpha)
    new_frame.set_edgecolor(edgecolor)
    new_frame.set_linewidth(linewidth)


def style_legend(ax: plt.Axes) -> None:
    frame = ax.get_legend().get_frame()
    frame.set_facecolor("white")
    frame.set_alpha(0.8)
    frame.set_edgecolor("black")
    frame.set_linewidth(0.5)


def shade_zoom_region(ax: plt.Axes, zoom_x: tuple[float, float]) -> None:
    x0, x1 = zoom_x
    xmin, xmax = ax.get_xlim()
    ax.axvspan(xmin, x0, color="0.8", alpha=0.35, zorder=0)
    ax.axvspan(x1, xmax, color="0.8", alpha=0.35, zorder=0)


def set_zoom_ylim(ax: plt.Axes, x: np.ndarray, ys: list[np.ndarray], zoom_x: tuple[float, float], pad_frac: float = 0.08) -> None:
    mask = (x >= zoom_x[0]) & (x <= zoom_x[1])
    y_all = np.concatenate([y[mask] for y in ys])
    y_all = y_all[np.isfinite(y_all)]
    ymin, ymax = float(y_all.min()), float(y_all.max())
    pad = pad_frac * (ymax - ymin) if ymax > ymin else (1e-6 if ymin == 0 else 0.05 * abs(ymin))
    ax.set_ylim(ymin - pad, ymax + pad)


def split_zoom_axes(fig, outer_left: float, outer_right_end: float, bottom: float = 0.18, height: float = 0.74, gap: float = 0.02):
    """(full | gap | zoom) axes pair, 3/5 vs 2/5 widths."""
    inner_w = outer_right_end - outer_left - gap
    w_left, w_right = inner_w * 3 / 5, inner_w * 2 / 5
    ax_full = fig.add_axes([outer_left, bottom, w_left, height])
    dx, dy = 0.01, 0.02
    ax_zoom = fig.add_axes([outer_left + w_left + gap + dx, bottom + dy, w_right - 2 * dx, height - 2 * dy])
    return ax_full, ax_zoom


def draw_function_curves(ax, f_preds, x_eval, x_data, y_data) -> None:
    data = STYLES["data"]
    ax.scatter(x_data, y_data, c=data["color"], s=5, alpha=0.6, label=data["label"], zorder=data["zorder"], edgecolors="darkmagenta", linewidths=0.5)
    for name in METHODS:
        s = STYLES[name]
        ax.plot(x_eval, f_preds[name], color=s["color"], linestyle=s["linestyle"], linewidth=s["linewidth"], alpha=s["alpha"], zorder=s["zorder"], label=r"$f^\theta$ -- " + s["label"])
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("x")


def draw_derivative_curves(ax, df_dx_preds, s_preds, x_eval) -> None:
    line = STYLES["constraint_line"]
    ax.axhline(y=0, color=line["color"], linestyle=line["linestyle"], linewidth=line["linewidth"], alpha=line["alpha"], zorder=line["zorder"])
    for name in METHODS:
        s = STYLES[name]
        df_dx = df_dx_preds[name]
        ax.plot(x_eval, df_dx, color=s["color"], linestyle=s["linestyle"], linewidth=s["linewidth"], alpha=s["alpha"], zorder=s["zorder"], label=r"$\partial f^\theta$ -- " + s["label"])
        mask = df_dx < 0
        if mask.any():
            ax.fill_between(x_eval, df_dx, 0, where=mask, color=s["color"], alpha=0.3)
    for name, slack in s_preds.items():
        rs = STYLES["slack_net"]
        ax.plot(x_eval, slack, color=rs["color"], linestyle=rs["linestyle"], linewidth=rs["linewidth"], alpha=rs["alpha"], zorder=rs["zorder"], label=rs["label"])
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("x")


def finalize_full_legend(ax: plt.Axes) -> None:
    ax.legend(loc="best", fontsize=6)
    style_legend(ax)
    apply_legend_order(ax)
    style_legend(ax)


def finish_zoom(ax_full, ax_zoom, zoom_x) -> None:
    ax_zoom.set_xlim(*zoom_x)
    ax_zoom.set_xlabel("")
    ax_zoom.yaxis.tick_right()
    ax_zoom.yaxis.set_label_position("right")


def draw_function_split_zoom_into(fig, f_preds, x_eval, x_data, y_data, x_train, zoom_x, outer_left, outer_right_end) -> None:
    ax_full, ax_zoom = split_zoom_axes(fig, outer_left, outer_right_end)
    draw_function_curves(ax_full, f_preds, x_eval, x_data, y_data)
    ax_full.set_xlim(-1.0, 1.0)
    shade_zoom_region(ax_full, zoom_x)
    finalize_full_legend(ax_full)
    draw_function_curves(ax_zoom, f_preds, x_eval, x_data, y_data)
    finish_zoom(ax_full, ax_zoom, zoom_x)
    set_zoom_ylim(ax_zoom, x_eval, [f_preds[n] for n in METHODS], zoom_x)
    ax_zoom.xaxis.set_minor_locator(FixedLocator(x_train))
    ax_full.indicate_inset_zoom(ax_zoom, edgecolor="black", alpha=1.0, linewidth=0.6)


def draw_derivative_split_zoom_into(fig, df_dx_preds, s_preds, x_eval, x_train, zoom_x, outer_left, outer_right_end) -> None:
    ax_full, ax_zoom = split_zoom_axes(fig, outer_left, outer_right_end)
    draw_derivative_curves(ax_full, df_dx_preds, s_preds, x_eval)
    ax_full.set_xlim(-1.0, 1.0)
    shade_zoom_region(ax_full, zoom_x)
    finalize_full_legend(ax_full)
    draw_derivative_curves(ax_zoom, df_dx_preds, s_preds, x_eval)
    finish_zoom(ax_full, ax_zoom, zoom_x)
    ys = [df_dx_preds[n] for n in METHODS] + list(s_preds.values()) + [np.zeros_like(x_eval)]
    set_zoom_ylim(ax_zoom, x_eval, ys, zoom_x)
    mask = (x_eval >= zoom_x[0]) & (x_eval <= zoom_x[1])
    max_in_zoom = np.nanmax([np.nanmax(y[mask]) for y in ys])
    if max_in_zoom > 0:
        ymin, _ = ax_zoom.get_ylim()
        if 0.5 * max_in_zoom > ymin:
            ax_zoom.set_ylim(ymin, 0.5 * max_in_zoom)
    ax_zoom.xaxis.set_minor_locator(FixedLocator(x_train))
    ax_full.indicate_inset_zoom(ax_zoom, edgecolor="black", alpha=1.0, linewidth=0.6)


def plot(sweep: Path, seed: int, out: Path, zoom_x: tuple[float, float], num_eval: int = 1000) -> None:
    x_eval = torch.linspace(-1.0, 1.0, num_eval)
    f_preds, df_dx_preds, s_preds = {}, {}, {}
    for name in METHODS:
        run_dir, = (sweep / "jobs" / name).glob(f"**/seed_{seed}")
        problem, model, method = load(run_dir)
        with torch.no_grad():
            f_preds[name] = model(x_eval).numpy()
        with torch.enable_grad():
            x = x_eval.detach().requires_grad_(True)
            f = model(x)
            df_dx_preds[name] = torch.autograd.grad(f, x, grad_outputs=torch.ones_like(f))[0].detach().numpy()
        if hasattr(method, "slack_net"):
            with torch.no_grad():
                s_preds[name] = method.eps["dfdx"] + method.slack_net(x_eval.unsqueeze(-1)).squeeze(-1).numpy()
    x_data, y_data = problem.data["x"].numpy(), problem.data["y"].numpy()
    x_train = problem.points(None)["dfdx"].squeeze(-1).numpy()
    x_np = x_eval.numpy()

    apply_style(usetex=True)
    fig = plt.figure(figsize=(1.25 * ROW_WIDTH_DOUBLE_COLUMN, FIGSIZE[1]))
    left, right = fig.subfigures(1, 2, wspace=0.04)
    draw_function_split_zoom_into(left, f_preds, x_np, x_data, y_data, x_train, zoom_x, 0.06, 0.97)
    draw_derivative_split_zoom_into(right, df_dx_preds, s_preds, x_np, x_train, zoom_x, 0.06, 0.97)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    target = parser.parse_args().target
    plot(target, SEED, target / "comparison_split_zoom_double_column", ZOOM_X)
