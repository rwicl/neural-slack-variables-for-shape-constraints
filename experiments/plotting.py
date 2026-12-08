"""Shared figure style and LaTeX table writers."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scienceplots  # noqa: F401
from matplotlib.offsetbox import AnchoredText

ROW_WIDTH_SINGLE_COLUMN = 3.25063
ROW_WIDTH_DOUBLE_COLUMN = 6.75133
TEXT_WIDTH = 5.5
TEXT_HEIGHT = 9.0
FIGURE_SCALE = 1.2


def apply_style(usetex: bool = False) -> None:
    """Paper style: scienceplots ``science`` with 8 pt fonts and framed legends."""
    plt.style.use("science")
    mpl.rcParams.update({
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "legend.frameon": True,
        "legend.framealpha": 0.8,
        "legend.fancybox": True,
        "legend.edgecolor": "black",
        "legend.facecolor": "white",
        "text.usetex": usetex,
        "font.family": "serif",
    })


GRID_LEFT, GRID_TOP, GRID_BOTTOM = 0.32, 0.06, 0.58
GRID_RIGHT = GRID_LEFT
GRID_GAP = GRID_ROW_GAP = 0.1
GRID_WIDTH = FIGURE_SCALE * TEXT_WIDTH / 2


def panel_grid(width: float = GRID_WIDTH) -> tuple[plt.Figure, np.ndarray]:
    """A 2 x 2 grid of square axes at fixed positions, for figures that sit side by side as subfigures.

    Every figure of this grid and width has the same size and panel positions, so two of them printed at the same width
    align panel for panel; save them with :func:`save_grid`, since cropping to the content would move the panels. All
    panels share the x axis and the panels of a row the y axis; the y tick labels sit right of the right column, the y
    labels left of the left column, and only the bottom row keeps x tick labels.

    Parameters
    ----------
    width : float, optional
        Figure width in inches, drawn at ``FIGURE_SCALE`` times its printed width; the panels grow with it, the margins
        and gaps do not (default: half the text width).

    Returns
    -------
    tuple[plt.Figure, np.ndarray]
        The figure and its ``[2, 2]`` axes, rows from the top.
    """
    side = (width - GRID_LEFT - GRID_RIGHT - GRID_GAP) / 2
    height = GRID_TOP + 2 * side + GRID_ROW_GAP + GRID_BOTTOM
    fig = plt.figure(figsize=(width, height))
    axes = np.empty((2, 2), dtype=object)
    for row in range(2):
        for column in range(2):
            x0 = GRID_LEFT + column * (side + GRID_GAP)
            y0 = height - GRID_TOP - (row + 1) * side - row * GRID_ROW_GAP
            axes[row, column] = fig.add_axes([x0 / width, y0 / height, side / width, side / height], sharex=axes[0, 0], sharey=axes[row, 0])
    for axis in axes[0]:
        axis.tick_params(axis="x", labelbottom=False)
    for axis in axes[:, 0]:
        axis.tick_params(axis="y", labelleft=False)
    for axis in axes[:, 1]:
        axis.tick_params(axis="y", labelleft=False, labelright=True)
    return fig, axes


def save_grid(fig: plt.Figure, path: Path) -> None:
    """Save a :func:`panel_grid` figure at its full size; the paper style's ``savefig.bbox: tight`` would crop it."""
    fig.savefig(path, bbox_inches=fig.bbox_inches)


def grid_legend(fig: plt.Figure, handles: list, labels: list[str], title: str) -> None:
    """One-row legend of a :func:`panel_grid` figure, led by ``title`` and centred under the panels."""
    width = fig.get_figwidth()
    centre = (GRID_LEFT + (width - GRID_RIGHT)) / 2 / width
    blank = plt.Line2D([], [], linestyle="none")
    fig.legend([blank, *handles], [title, *labels], loc="lower center", bbox_to_anchor=(centre, 0.0), ncol=len(handles) + 1, frameon=False, handlelength=1.4, handletextpad=0.3, columnspacing=0.7, borderaxespad=0.2)


def label_box(axis: plt.Axes, text: str) -> None:
    """Framed panel label in the upper left, drawn like the legends."""
    label = AnchoredText(text, loc="upper left", frameon=True, borderpad=0.4, prop={"size": mpl.rcParams["legend.fontsize"]})
    label.patch.set_boxstyle("round,pad=0.,rounding_size=0.2")
    label.patch.set(edgecolor=mpl.rcParams["legend.edgecolor"], alpha=mpl.rcParams["legend.framealpha"], linewidth=mpl.rcParams["axes.linewidth"])
    label.zorder = 6
    axis.add_artist(label)


def sci(value: float, digits: int = 2, minus: str = "-") -> str:
    """Scientific notation with ``digits`` significant digits; exact zero is ``0``."""
    return "0" if value == 0 else f"{value:.{digits - 1}e}".replace("-", minus)


def mean_std(values: pd.Series, minus: str = "-") -> str:
    """``mean ± std`` cell in scientific notation, ``0`` when every value is zero."""
    if (values == 0).all():
        return "0"
    return f"{sci(values.mean(), minus=minus)} ± {sci(values.std(ddof=1), minus=minus)}"


def median_range(values: pd.Series, minus: str = "-") -> str:
    """``median [min, max]`` cell in scientific notation, the value alone for a single entry."""
    if len(values) == 1:
        return sci(values.iloc[0], minus=minus)
    return f"{sci(values.median(), minus=minus)} [{sci(values.min(), minus=minus)}, {sci(values.max(), minus=minus)}]"


def write_headline_table(endpoints: pd.DataFrame, labels: dict[str, str], constraint: str, path: Path) -> None:
    """Per method ``mae`` and the seeds satisfying one constraint over the learning rate decay and at the end.

    ``mae`` is ``mean ± std`` over all seeds; a seed satisfies the constraint over the decay when none of its
    evaluations in the tail window violates it.

    Parameters
    ----------
    endpoints : pd.DataFrame
        One row per run with ``key``, ``mae``, ``eval-{constraint}`` and ``tail`` (fraction of tail
        evaluations with a violation).
    labels : dict[str, str]
        Table label per method key, in row order.
    constraint : str
        Constraint key of the final violation rate.
    path : Path
        Destination ``.tex``; the per seed endpoints go next to it as ``.csv``.
    """
    rate = f"eval-{constraint}"
    endpoints.to_csv(path.with_suffix(".csv"), index=False)
    lines = [
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Method & $\delta_\text{mae}$ & $N_\text{sat}/N_\text{tot}$ (decay) & $N_\text{sat}/N_\text{tot}$ (final) \\",
        r"\midrule",
    ]
    for key, label in labels.items():
        group = endpoints[endpoints["key"] == key]
        n = len(group)
        cells = [label, mean_std(group["mae"]), f"{(group['tail'] == 0).sum()}/{n}", f"{(group[rate] == 0).sum()}/{n}"]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


SWEEP_METRICS = {"mae": r"$\delta_\text{mae}$", "rate": r"$\eta_\text{rate}$", "cond": r"$\eta_\text{cond}$", "tail": r"$\eta_\text{tail}$"}


def result_cells(rows: list[dict], index: dict[str, str], metrics: dict[str, str]) -> pd.DataFrame:
    """Table cells of aggregated results, one row per entry of ``rows``, for :func:`write_table`.

    Parameters
    ----------
    rows : list[dict]
        Aggregated results with ``n_sat``, ``n_total`` and ``<metric>_mean``, ``<metric>_std`` per metric.
    index : dict[str, str]
        The keys of a row that label it, outermost first, to the headers of their columns.
    metrics : dict[str, str]
        Metric names to the headers of their ``mean ± std`` columns, in column order, after the satisfied seeds.

    Returns
    -------
    pd.DataFrame
        String cells indexed by the labels.
    """
    labels = pd.MultiIndex.from_tuples([tuple(row[k] for k in index) for row in rows], names=list(index.values()))
    cells = [
        {r"$N_\text{sat}/N_\text{tot}$": f"{int(row['n_sat'])}/{int(row['n_total'])}"}
        | {header: f"{row[f'{m}_mean']:.1e} ± {row[f'{m}_std']:.1e}".replace("-", "−") for m, header in metrics.items()}
        for row in rows
    ]
    return pd.DataFrame(cells, index=labels)


def write_table(cells: pd.DataFrame, path: Path) -> None:
    r"""Booktabs ``tabular`` of string cells, laid out as the frame is.

    Each index level is a left-aligned column headed by its name; at every level but the last, a run of equal
    labels within the enclosing run is one ``\multirow``. Top-level groups are separated by ``\addlinespace``
    under a two-level index and by ``\midrule`` under a deeper one. The cell columns are right-aligned and headed
    by their names; with a second column level, each first-level header that is not blank spans its subheaders
    over a ``\cmidrule``. A NaN cell prints a dash, and a header whose cells in a row are all NaN one dash across
    them.

    Parameters
    ----------
    cells : pd.DataFrame
        Strings or NaN.
    path : Path
        Destination ``.tex``.
    """
    path.write_text("\n".join(tabular_lines(cells)) + "\n")


def write_stacked_table(blocks: list[pd.DataFrame], path: Path) -> None:
    r"""One booktabs ``tabular`` of the :func:`write_table` layouts of ``blocks``, each with its own header,
    separated by heavy rules, so that their columns align.

    The blocks have the same numbers of index levels and columns; a block pads the columns it lacks with blank
    headers and empty cells.

    Parameters
    ----------
    blocks : list[pd.DataFrame]
        Cells of each block, as for :func:`write_table`.
    path : Path
        Destination ``.tex``.
    """
    tables = [tabular_lines(cells) for cells in blocks]
    spec, = {table[0] for table in tables}
    lines = [spec, r"\toprule"]
    for i, table in enumerate(tables):
        lines += ([r"\midrule[\heavyrulewidth]"] if i else []) + table[2:-2]
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def tabular_lines(cells: pd.DataFrame) -> list[str]:
    """The lines of the :func:`write_table` ``tabular`` of ``cells``."""
    depth = cells.index.nlevels
    keys = [key if isinstance(key, tuple) else (key,) for key in cells.index]
    headers = cells.columns.unique(level=0)
    widths = [cells[header].shape[1] if cells.columns.nlevels == 2 else 1 for header in headers]
    lines = [rf"\begin{{tabular}}{{@{{}}{'l' * depth}{'r' * cells.shape[1]}@{{}}}}", r"\toprule"]
    if cells.columns.nlevels == 2:
        starts = [depth + 1 + sum(widths[:i]) for i in range(len(widths))]
        lines.append(" & ".join([""] * depth + [rf"\multicolumn{{{w}}}{{c}}{{{h}}}" if h.strip() else " & ".join([""] * w) for h, w in zip(headers, widths)]) + r" \\")
        lines.append("".join(rf"\cmidrule(lr){{{s}-{s + w - 1}}}" for h, s, w in zip(headers, starts, widths) if h.strip()))
    lines += [" & ".join([*cells.index.names, *cells.columns.get_level_values(-1)]) + r" \\", r"\midrule"]
    for i, (key, (_, row)) in enumerate(zip(keys, cells.iterrows())):
        if i and depth > 1 and key[0] != keys[i - 1][0]:
            lines.append(r"\addlinespace" if depth == 2 else r"\midrule")
        labels = []
        for level, label in enumerate(key):
            if level == depth - 1:
                labels.append(f"{label}")
            elif i and key[: level + 1] == keys[i - 1][: level + 1]:
                labels.append("")
            else:
                span = next((n for n, other in enumerate(keys[i:]) if other[: level + 1] != key[: level + 1]), len(keys) - i)
                labels.append(rf"\multirow[t]{{{span}}}{{*}}{{{label}}}")
        values = []
        for header, width in zip(headers, widths):
            block = row[header] if cells.columns.nlevels == 2 else row[[header]]
            values += [rf"\multicolumn{{{width}}}{{c}}{{---}}"] if block.isna().all() else ["---" if pd.isna(v) else v for v in block]
        lines.append(" & ".join([*labels, *values]) + r" \\")
    return lines + [r"\bottomrule", r"\end{tabular}"]
