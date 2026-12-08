"""Evaluate the configurations selected by the slack selection and EMA sweeps on fresh seeds."""

import sys
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from experiments.monotone.fresh_seeds.regenerate import regenerate
from experiments.monotone.orchestrate import launch
from experiments.sweep import resume_argv


@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    output_dir = Path(HydraConfig.get().runtime.output_dir).resolve()
    launch(cfg, Path(__file__).resolve().parent / "run_configs", output_dir)
    regenerate(output_dir)


if __name__ == "__main__":
    import os

    sys.argv = resume_argv(sys.argv)
    os.chdir(Path(__file__).resolve().parent)
    main()
