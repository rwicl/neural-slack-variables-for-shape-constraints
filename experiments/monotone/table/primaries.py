"""Headline table of evaluations with different primary networks, one column group per evaluation.

Usage: ``primaries.py <dir>``, where ``<dir>/sources.yaml`` maps each column group label (e.g. ``MLP``) to
``{run: <evaluation directory relative to <dir>>, omit: [<run key>, ...]}``; ``table.tex`` is written to ``<dir>``.
``omit`` (optional) lists the methods shown as ``---`` in that group, e.g. an architecture with no counterpart for
that primary network.
"""

import argparse
from pathlib import Path

import pandas as pd
import yaml
from omegaconf import OmegaConf

from experiments.monotone.summary import run_statistics
from experiments.monotone.table.regenerate import LABELS
from experiments.plotting import mean_std
from experiments.sweep import endpoints

RATE = "eval-dfdx"


def cells(group: pd.DataFrame) -> list[str]:
    """``mae`` as ``mean ± std`` over all seeds and the seeds satisfying the constraint over the tail window and at
    the end, as in :func:`experiments.plotting.write_headline_table`."""
    n = len(group)
    return [mean_std(group["mae"]), f"{(group['tail'] == 0).sum()}/{n}", f"{(group[RATE] == 0).sum()}/{n}"]


def regenerate(target: Path) -> None:
    sources = yaml.safe_load((target / "sources.yaml").read_text())
    runs, omitted = {}, {}
    for label, source in sources.items():
        directory = (target / source["run"]).resolve()
        runs[label] = endpoints(directory)
        runs[label]["tail"] = [run_statistics(d)["tail"] for d in runs[label]["run_dir"]]
        omitted[label] = set(source.get("omit", []))
    first = (target / next(iter(sources.values()))["run"]).resolve()
    keys = list(OmegaConf.load(first / ".hydra" / "config.yaml").runs)
    lines = [
        r"\begin{tabular}{l" + "crr" * len(runs) + "}",
        r"\toprule",
        " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{label} $f^\theta$}}" for label in runs) + r" \\",
        " ".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(runs))),
        "Method" + r" & $\delta_\text{mae}$ & Tail & Final" * len(runs) + r" \\",
        r"\midrule",
    ]
    for key in keys:
        row = [LABELS[key]]
        for label, frame in runs.items():
            row += ["---"] * 3 if key in omitted[label] else cells(frame.set_index("key").loc[[key]])
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (target / "table.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    regenerate(parser.parse_args().target)
