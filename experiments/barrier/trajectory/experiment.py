"""Training trajectories of one penalty and one NSV run of the barrier slack selection sweep, evaluated densely."""

import sys
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from experiments import sweep
from experiments.barrier.trajectory.regenerate import regenerate
from experiments.sweep import resume_argv

RUN_SCRIPT = Path(__file__).resolve().parents[1] / "run.py"
SWEEP_CONF = Path(__file__).resolve().parents[1] / "slack_selection" / "conf"


@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    output_dir = Path(HydraConfig.get().runtime.output_dir).resolve()
    runs = OmegaConf.to_container(cfg.runs, resolve=True)
    sweep.launch(RUN_SCRIPT, SWEEP_CONF, [RUN_SCRIPT.parent / "conf"], runs, f"seed={cfg.seed}", list(cfg.overrides), output_dir, len(runs))
    regenerate(output_dir)


if __name__ == "__main__":
    import os

    sys.argv = resume_argv(sys.argv)
    os.chdir(Path(__file__).resolve().parent)
    main()
