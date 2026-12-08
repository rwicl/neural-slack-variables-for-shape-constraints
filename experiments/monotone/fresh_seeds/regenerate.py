"""Per seed results and paired differences of the selected configurations on fresh seeds."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from experiments.sweep import endpoints

LABELS = {"nsv_default": "Neural slack, matched default", "nsv_selected": "Neural slack, selected", "ema": "Pointwise EMA"}
RATE = "eval-dfdx"


def _label(key: str, group: pd.DataFrame) -> str:
    return rf"{LABELS[key]}, $h={group['method.half_life'].iloc[0]:g}$" if key == "ema" else LABELS[key]


def write_seeds(runs: pd.DataFrame, path: Path) -> None:
    """One row per run key: the MAE of every seed (``\\dagger`` where infeasible), the satisfied seeds and
    ``mean ± std`` of the MAE."""
    seeds = sorted(runs["seed"].unique())
    lines = [
        rf"\begin{{tabular}}{{@{{}}l{'r' * (len(seeds) + 2)}@{{}}}}",
        r"\toprule",
        " & ".join(["Target", *[f"Seed {i + 1}" for i in range(len(seeds))], r"$N_\text{sat}/N_\text{tot}$", r"$\delta_\text{mae}$"]) + r" \\",
        r"\midrule",
    ]
    for key in LABELS:
        group = runs[runs["key"] == key].set_index("seed").loc[seeds]
        cells = [f"{m:.4f}" + (r"$^\dagger$" if v > 0 else "") for m, v in zip(group["mae"], group[RATE])]
        n_sat = int((group[RATE] == 0).sum())
        row = [_label(key, group), *cells, f"{n_sat}/{len(group)}", f"{group['mae'].mean():.4f} ± {group['mae'].std(ddof=1):.4f}"]
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def paired(runs: pd.DataFrame) -> pd.DataFrame:
    """Per seed MAE difference of each NSV key to the EMA key: mean and 95% t interval."""
    ema = runs[runs["key"] == "ema"].set_index("seed")["mae"]
    rows = []
    for key in ("nsv_default", "nsv_selected"):
        diff = runs[runs["key"] == key].set_index("seed")["mae"] - ema
        half = stats.t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
        rows.append({"key": key, "n": len(diff), "mean": diff.mean(), "lo": diff.mean() - half, "hi": diff.mean() + half})
    return pd.DataFrame(rows)


def regenerate(output_dir: Path) -> None:
    """Write ``fresh_seeds_table.tex`` (:func:`write_seeds`), ``paired.csv`` (:func:`paired`) and the per seed
    endpoints ``fresh_seeds.csv``."""
    runs = endpoints(output_dir)
    runs.to_csv(output_dir / "fresh_seeds.csv", index=False)
    write_seeds(runs, output_dir / "fresh_seeds_table.tex")
    paired(runs).to_csv(output_dir / "paired.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    regenerate(parser.parse_args().output_dir)
