"""Evaluate finished runs of a volatility method comparison, and calibrate those of seed 0.

Usage: ``evaluate.py <sweep dir> [<run dir> ...]``; without run directories, every run of the sweep. The
evaluation and calibration settings are the sweep's own, so runs can be evaluated while the sweep still trains.
"""

import argparse
import logging
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from experiments.sweep import collect
from experiments.vol_autodec.calibrate import calibrate_run
from experiments.vol_autodec.evaluate import evaluate_run

log = logging.getLogger(__name__)

CALIBRATED_SEED = 0


def evaluate(cfg: DictConfig, run_dirs: list[Path]) -> None:
    """:func:`evaluate_run` of each run and :func:`calibrate_run` of each run of seed :data:`CALIBRATED_SEED`,
    with the settings of the comparison ``cfg``."""
    evaluation = OmegaConf.to_container(cfg.evaluation, resolve=True)
    calibration = OmegaConf.to_container(cfg.calibration, resolve=True)
    for run_dir in run_dirs:
        log.info("Evaluating %s", run_dir)
        evaluate_run(run_dir, **evaluation)
        if run_dir.name == f"seed_{CALIBRATED_SEED}":
            log.info("Calibrating %s", run_dir)
            calibrate_run(run_dir, **calibration)


if __name__ == "__main__":
    from dotenv import load_dotenv

    parser = argparse.ArgumentParser()
    parser.add_argument("sweep_dir", type=Path)
    parser.add_argument("run_dirs", type=Path, nargs="*")
    args = parser.parse_args()
    load_dotenv()
    logging.basicConfig(level=logging.INFO)
    evaluate(OmegaConf.load(args.sweep_dir / ".hydra" / "config.yaml"), args.run_dirs or list(collect(args.sweep_dir)["run_dir"]))
