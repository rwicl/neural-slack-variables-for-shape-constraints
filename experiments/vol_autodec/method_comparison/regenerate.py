"""Tables and calibrated slice and surface figures of a volatility method comparison, merged over separately launched sweeps.

Usage: ``regenerate.py <dir>``, where ``<dir>/sources.yaml`` lists the sweep directories, relative to ``<dir>``;
the outputs are written to ``<dir>``. A sweep launched by ``experiment.py`` lists itself (``[.]``).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from omegaconf import OmegaConf

from experiments.plotting import apply_style, sci, write_stacked_table, write_table
from experiments.sweep import merge
from experiments.vol_autodec.calibrate import calibrated_surface
from experiments.vol_autodec.method_comparison.evaluate import CALIBRATED_SEED
from experiments.vol_autodec.method_comparison.plotting import plot_calibrated_slice, plot_calibrated_surface

CONSTRAINTS = {"cal": r"$\mathcal{C}_\text{cal}$", "str": r"$\mathcal{C}_\text{str}$"}
REGIMES = ("fitted_mean", "aggregate_posterior")
REGIME_NAMES = ("fitted", "posterior")
ETAS = {"rate": r"$\eta_\text{rate}$", "mean": r"$\eta_\text{mean}$", "max": r"$\eta_\text{max}$"}
N_VIOL = r"$N_\text{viol}/N_\text{tot}$"
MAE = r"$\delta_\text{mae}$"
LABELS = {
    "nsv": ("Neural slack", ""),
    "pen": ("Penalty", ""),
    "joint-neural-alm": ("Neural ALM", "joint"),
    "pdl-1": ("Neural ALM", "PDL-1"),
    "pdl-5": ("Neural ALM", "PDL-5"),
    "neural-ema": ("Neural EMA", ""),
}
MAIN = ("nsv", "pen", "joint-neural-alm", "pdl-1", "pdl-5")
APPENDIX = ("nsv", "pen", "joint-neural-alm", "pdl-1", "pdl-5", "neural-ema")
FIGURE = ("nsv", "pen")
FIGURE_SLICE = ("djx", 114, 0)
FIGURE_RANGE = (-0.25, 0.125)


def mean_std(values: pd.Series, digits: int) -> str:
    """``mean ± std`` over seeds."""
    return f"{values.mean():.{digits}f} ± {values.std(ddof=1):.{digits}f}"


def violations(rows: pd.DataFrame, k: str) -> dict:
    """Pooled over surfaces (and seeds): surfaces with a violation, their number, the fraction of violating grid
    cells, and the mean and maximum shortfall ``-c`` over violating cells, NaN without violations."""
    n_violating = rows[f"{k}-n-violating"].sum()
    return {
        f"{k}-viol": int((rows[f"{k}-n-violating"] > 0).sum()),
        "surfaces": len(rows),
        f"{k}-rate": n_violating / rows[f"{k}-n"].sum(),
        f"{k}-mean": rows[f"{k}-shortfall"].sum() / n_violating if n_violating else np.nan,
        f"{k}-max": -rows[f"{k}-min-c"].min() if n_violating else np.nan,
    }


CALIBRATION_COLUMNS = (
    "calib-surfaces", "calib-viol", "calib-loss",
    *(f"calib-{k}-{name}" for k in ("cal", "str") for name in ("viol", "rate", "mean", "max", "steps")),
)


def calibration(rows: pd.DataFrame) -> dict:
    """Pooled over surfaces at the last calibration step: surfaces violating either constraint, the
    :func:`violations` of each, the mean number of violating steps per constraint after the start, and the
    mean final loss."""
    steps = rows[rows["step"] > 0]
    final = steps[steps["step"] == steps["step"].max()]
    out = {"calib-viol": int(((final["cal-min-c"] < 0) | (final["str-min-c"] < 0)).sum())}
    for k in CONSTRAINTS:
        out |= {f"calib-{name}": v for name, v in violations(final, k).items()}
        out[f"calib-{k}-steps"] = (steps[f"{k}-min-c"] < 0).groupby([steps["run"], steps["dataset"], steps["sample_id"]]).sum().mean()
    out["calib-loss"] = final["loss"].mean()
    return out


def per_run(run_dir: Path) -> dict:
    """IV MAE of the fitted means, training hours, and the evaluation rows of one run."""
    evaluation = pd.read_csv(run_dir / "evaluation.csv")
    fitted = evaluation[evaluation["regime"] == "fitted_mean"]
    return {
        "mae": fitted["abs-error"].sum() / fitted["n-quotes"].sum(),
        "hours": pd.read_csv(run_dir / "metrics.csv")["time"].sum() / 3600,
        "evaluation": evaluation,
    }


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    """One row per setting of :func:`~experiments.sweep.merge`, with its ``key`` and neural EMA half life,
    the evaluation pooled over its evaluated seeds and the calibration of its seed :data:`CALIBRATED_SEED`,
    NaN while that is not written.

    A run without ``evaluation.csv`` is still training or awaits evaluation and is left out, so a sweep can be
    regenerated while it runs; ``seeds`` and the surface counts show how many runs a setting pools."""
    runs = runs[[(Path(d) / "evaluation.csv").exists() for d in runs["run_dir"]]]
    rows = []
    for setting, group in runs.groupby("setting", sort=False):
        first = group.iloc[0]
        results = [per_run(Path(d)) for d in group["run_dir"]]
        evaluation = pd.concat([r["evaluation"] for r in results])
        row = {
            "setting": setting,
            "key": first["key"],
            "method.half_life": first.get("method.half_life", np.nan),
            "seeds": len(group),
            "calibrated_run": str(calibrated := group.loc[group["seed"] == CALIBRATED_SEED, "run_dir"].item()),
            "mae": mean_std(pd.Series([r["mae"] for r in results]), 5),
            "hours": min(r["hours"] for r in results),
        }
        for regime in REGIMES:
            rows_regime = evaluation[evaluation["regime"] == regime]
            for k in CONSTRAINTS:
                row |= {f"{regime}-{name}": v for name, v in violations(rows_regime, k).items()}
        path = Path(calibrated) / "calibration.csv"
        rows.append(row | (calibration(pd.read_csv(path).assign(run=str(calibrated))) if path.exists() else dict.fromkeys(CALIBRATION_COLUMNS, np.nan)))
    return pd.DataFrame(rows)


def label(row: pd.Series) -> tuple[str, str]:
    """Method and variant label of a setting."""
    method, variant = LABELS[row["key"]]
    if row["key"] == "neural-ema" and pd.notna(row["method.half_life"]):
        variant = rf"$h = {row['method.half_life']:g}$"
    return method, variant


def select(summary: pd.DataFrame, keys: tuple[str, ...]) -> pd.DataFrame:
    """The settings of ``keys`` in that order, those of one key by half life, indexed by :func:`label`; the
    unnamed variant level makes :func:`~experiments.plotting.write_table` space the methods apart.

    A key without a finished run keeps one row of NaN, which the tables print as dashes."""
    rows = pd.concat([
        settings.sort_values("method.half_life") if len(settings := summary[summary["key"] == key]) else pd.DataFrame({"key": [key]})
        for key in keys
    ])
    return rows.set_index(pd.MultiIndex.from_tuples(rows.apply(label, axis=1), names=["Method", ""]))


def count_cell(n: float, total: float) -> str | float:
    """``n/total``, or NaN, which :func:`~experiments.plotting.write_table` prints as a dash."""
    return f"{int(n)}/{int(total):,}" if pd.notna(n) else np.nan


def fixed_cell(value: float, digits: int) -> str | float:
    return f"{value:.{digits}f}" if pd.notna(value) else np.nan


def eta_cell(value: float) -> str | float:
    """:func:`~experiments.plotting.sci`, or NaN, which :func:`~experiments.plotting.write_table` prints as a dash."""
    return sci(value, minus="−") if np.isfinite(value) else np.nan


def violation_columns(rows: pd.DataFrame, regime: str) -> dict:
    """Per constraint, :data:`N_VIOL` and :data:`ETAS` of ``regime``, keyed by (constraint, statistic) headers."""
    columns = {}
    for k, constraint in CONSTRAINTS.items():
        columns[(constraint, N_VIOL)] = [count_cell(r[f"{regime}-{k}-viol"], r[f"{regime}-surfaces"]) for _, r in rows.iterrows()]
        columns |= {(constraint, header): [eta_cell(v) for v in rows[f"{regime}-{k}-{eta}"]] for eta, header in ETAS.items()}
    return columns


def main_cells(rows: pd.DataFrame) -> pd.DataFrame:
    """IV MAE, and surfaces violating each constraint at the fitted means, in the aggregate posterior and
    after held-out calibration, keyed by (regime, constraint) headers."""
    columns = {("", MAE): list(rows["mae"])}
    for regime, name in zip(REGIMES, REGIME_NAMES):
        for k, constraint in CONSTRAINTS.items():
            columns[(rf"\regime{{{name}}}", constraint)] = [count_cell(r[f"{regime}-{k}-viol"], r[f"{regime}-surfaces"]) for _, r in rows.iterrows()]
    for k, constraint in CONSTRAINTS.items():
        columns[(r"\regime{holdout}", constraint)] = [count_cell(r[f"calib-{k}-viol"], r["calib-surfaces"]) for _, r in rows.iterrows()]
    return pd.DataFrame(columns, index=rows.index)


def appendix_cells(rows: pd.DataFrame, regime: str) -> pd.DataFrame:
    """One block of the appendix table: :func:`violation_columns` and then the three trailing columns of
    ``regime`` (``fitted``, ``posterior`` or ``holdout``), with the regime as the header of the method column.

    Every block has the same number of columns, so that they share one tabular; a column a regime lacks has a
    blank header and empty cells. The blank first-level headers differ in their number of spaces, since
    :func:`~experiments.plotting.write_table` merges the columns of one first-level header, and a blank
    second-level name keeps pandas from collapsing a single column under its header."""
    blank = [""] * len(rows)
    prefix = {"fitted": "fitted_mean", "posterior": "aggregate_posterior", "holdout": "calib"}[regime]
    trailing = {
        "fitted": {(" ", MAE): list(rows["mae"]), ("  ", "Time (h)"): [fixed_cell(v, 1) for v in rows["hours"]], ("   ", " "): blank},
        "posterior": {(" ", " "): blank, ("  ", " "): blank, ("   ", " "): blank},
        "holdout": {(" ", r"Loss $\ell$"): [fixed_cell(v, 5) for v in rows["calib-loss"]]}
        | {("Steps", constraint): [fixed_cell(v, 2) for v in rows[f"calib-{k}-steps"]] for k, constraint in CONSTRAINTS.items()},
    }[regime]
    index = rows.index.set_names([rf"\regime{{{regime}}}", ""])
    return pd.DataFrame(violation_columns(rows, prefix) | trailing, index=index)


def write_tables(summary: pd.DataFrame, target: Path) -> None:
    """``main.tex`` of :data:`MAIN`, and ``appendix.tex``, the :func:`appendix_cells` of :data:`APPENDIX` in
    each regime stacked into one table."""
    write_table(main_cells(select(summary, MAIN)), target / "main.tex")
    rows = select(summary, APPENDIX)
    write_stacked_table([appendix_cells(rows, regime) for regime in ("fitted", "posterior", "holdout")], target / "appendix.tex")


def legend_label(key: str) -> str:
    method, variant = LABELS[key]
    return f"{method} ({variant})" if variant else method


def figure_candidates(summary: pd.DataFrame, keys: tuple[str, ...]) -> pd.DataFrame:
    """Held-out surfaces that ``keys[0]`` calibrates feasibly while every other key violates, with each key's final
    minimum constraint values and loss, the surfaces whose least violating other key violates most first.

    A key whose calibration is not written has NaN values, so it violates nowhere and leaves no candidate."""
    paths = {key: Path(summary.loc[summary["key"] == key, "calibrated_run"].item()) / "calibration.csv" for key in keys}
    finals = []
    for key, path in paths.items():
        if path.exists():
            rows = pd.read_csv(path)
            final = rows[rows["step"] == rows["step"].max()].set_index(["dataset", "sample_id"])[["cal-min-c", "str-min-c", "loss"]]
            finals.append(final.add_prefix(f"{key}-"))
    table = pd.concat(finals, axis=1)
    for key, path in paths.items():
        if not path.exists():
            table[[f"{key}-cal-min-c", f"{key}-str-min-c", f"{key}-loss"]] = np.nan
    table = table[[f"{key}-{column}" for key in keys for column in ("cal-min-c", "str-min-c", "loss")]]
    worst = {key: table[[f"{key}-cal-min-c", f"{key}-str-min-c"]].min(axis=1) for key in keys}
    others = pd.DataFrame({key: worst[key] for key in keys[1:]})
    table = table.assign(**{"others-worst": others.max(axis=1)})
    return table[(worst[keys[0]] >= 0) & (others < 0).all(axis=1)].sort_values("others-worst").reset_index()


def write_figure(summary: pd.DataFrame, calibration: dict, target: Path) -> None:
    """``calibrated_slice.pdf``: :data:`FIGURE_SLICE` at the saved calibration of the seed :data:`CALIBRATED_SEED`
    run of every key of :data:`FIGURE`, with the neural slack of the first; and ``calibrated_surface_<key>.pdf``,
    the whole surface of that slice at the calibration of each key."""
    name, index, s = FIGURE_SLICE
    eps = OmegaConf.load(Path(summary.loc[summary["key"] == FIGURE[0], "calibrated_run"].item()) / ".hydra" / "config.yaml").eps
    loaded = {
        key: calibrated_surface(Path(summary.loc[summary["key"] == key, "calibrated_run"].item()), name, index, calibration["datasets"], calibration["domain"])
        for key in FIGURE
    }
    surfaces = {key: (model, problem, batch) for key, (model, problem, _, batch) in loaded.items()}
    apply_style(usetex=True)
    plot_calibrated_slice(surfaces, loaded[FIGURE[0]][2].slack_net, s, {key: legend_label(key) for key in FIGURE}, FIGURE_RANGE, eps).savefig(target / "calibrated_slice.pdf", bbox_inches="tight")
    for key, (model, _, batch) in surfaces.items():
        plot_calibrated_surface(model, batch, key, FIGURE_RANGE).savefig(target / f"calibrated_surface_{key}.pdf", bbox_inches="tight", dpi=900)


def regenerate(target: Path) -> None:
    """Write ``summary.csv``, the tables, ``figure_candidates.csv`` and the figure of the sweeps listed in
    ``target/sources.yaml`` into ``target``; the figure reads the runs' saved calibration codes, on the surfaces
    that the comparison's current calibration settings build."""
    sources = [(target / d).resolve() for d in yaml.safe_load((target / "sources.yaml").read_text())]
    summary = summarize(merge(sources))
    summary.to_csv(target / "summary.csv", index=False)
    write_tables(summary, target)
    figure_candidates(summary, FIGURE).to_csv(target / "figure_candidates.csv", index=False)
    calibration = OmegaConf.to_container(OmegaConf.load(Path(__file__).parent / "conf" / "config.yaml").calibration, resolve=True)
    write_figure(summary, calibration, target)


if __name__ == "__main__":
    from dotenv import load_dotenv

    parser = argparse.ArgumentParser()
    parser.add_argument("target", type=Path)
    load_dotenv()
    regenerate(parser.parse_args().target)
