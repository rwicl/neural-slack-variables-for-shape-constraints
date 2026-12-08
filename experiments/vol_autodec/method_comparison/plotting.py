"""Calibrated slice and surface figures of a volatility method comparison."""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from tensordict import TensorDict
from torch.nn import Module

from experiments.plotting import FIGURE_SCALE, GRID_WIDTH, TEXT_WIDTH
from experiments.vol_autodec.model import AutoDecoder
from experiments.vol_autodec.problem import VolProblem

COLORS = {"nsv": "#00B945", "pen": "#9e9e9e", "slack": "#FF7F0E"}
CMAPS = {"nsv": "Greens", "pen": "Greys"}


def slice_curves(model: AutoDecoder, problem: VolProblem, batch: TensorDict, s: int, k: torch.Tensor) -> dict[str, np.ndarray]:
    """Implied volatility and both constraints of slice ``s`` of a one-surface ``batch`` at log-moneyness ``k: [K]``.

    The calendar constraint of slice ``s`` is the finite difference of total variance from slice ``s - 1``
    (from ``t = 0`` for the first slice), as in :meth:`~experiments.vol_autodec.problem.VolProblem.constraints`.
    """
    k = k.to(batch["slice_times"])[None]
    c = problem.constraints(model, batch.set("points", TensorDict({"cal": k, "str": k}, batch_size=batch.batch_size)))
    t = batch["slice_times"].squeeze(-1)
    with torch.no_grad():
        iv = model.decode_nodes(batch["params"][:, None], t[:, None], k[:, :, None].expand(-1, -1, t.shape[-1]))
    return {"iv": iv[0, :, s].numpy(), "cal": c["cal"][0, :, s, 0].detach().numpy(), "str": c["str"][0, :, s, 0].detach().numpy()}


def plot_calibrated_slice(surfaces: dict[str, tuple[AutoDecoder, VolProblem, TensorDict]], slack_net: Module, s: int, labels: dict[str, str], x_range: tuple[float, float], eps: float, num_points: int = 400) -> plt.Figure:
    """Market quotes and calibrated implied volatility (left), strike (middle) and calendar (right) constraint
    of slice ``s`` of one held-out surface, per run key of ``surfaces``, on the log-moneyness range ``x_range``,
    with the constraint margin ``eps`` marked on the constraint axes, and the neural slack ``eps + slack_net`` of
    the first key (NSV) at its calibration on the constraint axes.

    The batches of ``surfaces`` hold the same surface, each with the slice parameters of its calibration.
    The market is drawn as the mid with bid ask bars, at the quotes inside ``x_range``. The axes are titled by
    their quantity; the paper's caption names the slice. The legend lists the market, the other keys, the first
    key and its slack.
    """
    *_, batch = next(iter(surfaces.values()))
    lo, hi = x_range
    k_quotes = batch["log_moneyness"][0, :, s]
    shown = (k_quotes >= lo) & (k_quotes <= hi)
    k_quotes = k_quotes[shown]
    mid, bid, ask = (batch[f"implied_volatility_{f}"][0, :, s][shown].numpy() for f in ("mid", "bid", "ask"))
    k = torch.linspace(lo, hi, num_points, dtype=k_quotes.dtype)

    fig, (iv_axis, str_axis, cal_axis) = plt.subplots(1, 3, figsize=(FIGURE_SCALE * TEXT_WIDTH, FIGURE_SCALE * 1.55), sharex=True, layout="constrained")
    market = iv_axis.errorbar(
        k_quotes.numpy(), mid, yerr=[mid - bid, ask - mid],
        linewidth=0.7, elinewidth=0.7, capsize=1.5, capthick=0.7, alpha=0.75, fmt="-", color="magenta", label="Market", zorder=2,
    )
    handles = {}
    for order, (key, (model, problem, surface)) in enumerate(surfaces.items()):
        curves = slice_curves(model, problem, surface, s, k)
        for axis, curve in ((iv_axis, "iv"), (str_axis, "str"), (cal_axis, "cal")):
            handles[key], = axis.plot(k.numpy(), curves[curve], linewidth=0.8, color=COLORS[key], label=labels[key], zorder=3 + len(surfaces) - order)
    first, *others = surfaces
    _, problem, surface = surfaces[first]
    with torch.no_grad():
        slack = problem.evaluate(slack_net, surface.set("points", TensorDict({"cal": k[None], "str": k[None]}, batch_size=surface.batch_size)))
    for axis, curve in ((str_axis, "str"), (cal_axis, "cal")):
        slack_handle, = axis.plot(k.numpy(), eps + slack[curve][0, :, s, 0].numpy(), linewidth=0.8, linestyle="--", color=COLORS["slack"], label=r"$\varepsilon + s^\phi$", zorder=4 + len(surfaces))
    for axis, title in ((str_axis, r"$\mathcal{C}_\mathrm{str}$"), (cal_axis, r"$\mathcal{C}_\mathrm{cal}$")):
        axis.axhline(eps, color="#D62728", linestyle=":", linewidth=1.0, zorder=1)
        axis.set_title(title)
    iv_axis.set_title("Implied volatility")
    for axis in (iv_axis, str_axis, cal_axis):
        axis.set_xlabel("$k$")
        axis.grid(True, linestyle="--", alpha=0.3)
    legend = [market, *(handles[key] for key in others), handles[first], slack_handle]
    fig.legend(legend, [h.get_label() for h in legend], loc="outside upper center", ncols=len(legend))
    return fig


def plot_calibrated_surface(model: AutoDecoder, batch: TensorDict, key: str, x_range: tuple[float, float], num_points: int = 200) -> plt.Figure:
    """Calibrated implied volatility surface of a one-surface ``batch`` over log-moneyness ``x_range`` and expiry, with
    the decoded listed slices in the color of run ``key`` and the market mids with bid ask bars.

    Between the listed expiries, total variance is interpolated linearly in expiry, from ``w(0, k) = 0`` below the
    first; the surface starts at a quarter of the first expiry, where implied volatility is still defined.
    """
    valid = batch["slice_times"][0, :, 0].isfinite()
    times = batch["slice_times"][0, valid, 0]
    k = torch.linspace(*x_range, num_points, dtype=times.dtype)
    with torch.no_grad():
        iv_nodes = model.decode_nodes(batch["params"][:, None, valid], times[None, None], k[None, :, None].expand(1, -1, len(times)))[0]
    w_nodes = torch.cat([torch.zeros(len(k), 1, dtype=k.dtype), iv_nodes.square() * times], dim=1).numpy()
    t_nodes = np.concatenate([[0.0], times.numpy()])
    t = np.linspace(t_nodes[1] / 4, t_nodes[-1], num_points)
    w = np.stack([np.interp(t, t_nodes, w_k) for w_k in w_nodes])
    iv = np.sqrt(w / t)

    fig = plt.figure(figsize=(GRID_WIDTH, 0.75 * GRID_WIDTH))
    ax = fig.add_subplot(projection="3d", computed_zorder=False)
    K, T = np.meshgrid(k.numpy(), t, indexing="ij")
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(key, plt.get_cmap(CMAPS[key])(np.linspace(0.15, 0.8, 256)))
    ax.plot_surface(K, T, iv, cmap=cmap, vmin=np.percentile(iv, 5), vmax=np.percentile(iv, 95), alpha=0.7, linewidth=0, antialiased=False, shade=False, rstride=2, cstride=2, zorder=1, rasterized=True)
    market_colors = matplotlib.colors.LinearSegmentedColormap.from_list("magentas", ["magenta", "#D000D0"])(np.linspace(0, 1, len(times)))
    for s, t_s in enumerate(times.numpy()):
        ax.plot(k.numpy(), np.full(len(k), t_s), iv_nodes[:, s].numpy(), color=COLORS[key], linewidth=1.0, zorder=2)
        k_q = batch["log_moneyness"][0, :, valid][:, s].numpy()
        mid, bid, ask = (batch[f"implied_volatility_{f}"][0, :, valid][:, s].numpy() for f in ("mid", "bid", "ask"))
        shown = np.isfinite(mid) & (k_q >= k[0].item()) & (k_q <= k[-1].item())
        ax.scatter(k_q[shown], np.full(shown.sum(), t_s), mid[shown], color=market_colors[s], s=2, depthshade=False, zorder=4)
        bars = [[(k_i, t_s, b), (k_i, t_s, a)] for k_i, b, a in zip(k_q[shown], bid[shown], ask[shown])]
        ax.add_collection3d(Line3DCollection(bars, colors=[market_colors[s]], linewidths=0.6, alpha=0.9, zorder=3))
    ax.set_xlabel("$k$")
    ax.yaxis.set_rotate_label(False)
    ax.set_ylabel(r"$\tau$")
    ax.view_init(elev=25, azim=-60)
    return fig
