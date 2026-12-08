"""Select the slack network of the barrier certificate: architecture, width and slack learning rate."""

import sys
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from experiments import sweep
from experiments.barrier.slack_selection.regenerate import regenerate
from experiments.sweep import resume_argv

RUN_SCRIPT = Path(__file__).resolve().parents[1] / "run.py"


@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    output_dir = Path(HydraConfig.get().runtime.output_dir).resolve()
    runs = OmegaConf.to_container(cfg.runs, resolve=True)
    seeds = "seed=" + ",".join(f"{{init:{i},data:{42 + i},points:{i}}}" for i in range(cfg.num_seeds))
    sweep.launch(RUN_SCRIPT, Path(__file__).resolve().parent / "conf", [RUN_SCRIPT.parent / "conf"], runs, seeds, list(cfg.overrides), output_dir, cfg.n_jobs)
    regenerate(output_dir)


if __name__ == "__main__":
    import os

    sys.argv = resume_argv(sys.argv)
    os.chdir(Path(__file__).resolve().parent)
    main()
