"""Headline table of the selected configurations from a finished evaluation."""

import argparse
from pathlib import Path

from omegaconf import OmegaConf

from experiments.monotone.summary import run_statistics
from experiments.plotting import write_headline_table
from experiments.sweep import endpoints

LABELS = {"baseline": "Unconstrained", "pen": "Penalty", "lag": "Lagrangian", "alm": "ALM", "nsv": "NSV", "cmnn": "CMNN"}


def regenerate(output_dir: Path) -> None:
    """Write ``table.tex`` and the per seed endpoints ``table.csv``."""
    labels = {key: LABELS[key] for key in OmegaConf.load(output_dir / ".hydra" / "config.yaml").runs}
    runs = endpoints(output_dir)
    runs["tail"] = [run_statistics(d)["tail"] for d in runs["run_dir"]]
    write_headline_table(runs, labels, "dfdx", output_dir / "table.tex")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    regenerate(parser.parse_args().output_dir)
