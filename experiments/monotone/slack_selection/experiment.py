"""Select the slack network: architecture, width and slack learning rate."""

import sys
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from experiments.monotone.orchestrate import launch
from experiments.monotone.slack_selection.regenerate import regenerate
from experiments.sweep import resume_argv


@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    output_dir = Path(HydraConfig.get().runtime.output_dir).resolve()
    launch(cfg, Path(__file__).resolve().parent / "conf", output_dir)
    regenerate(output_dir)


if __name__ == "__main__":
    import os

    sys.argv = resume_argv(sys.argv)
    os.chdir(Path(__file__).resolve().parent)
    main()
