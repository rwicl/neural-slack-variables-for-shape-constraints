"""Launch monotone sweeps of :mod:`experiments.monotone.run`."""

from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from experiments import sweep

RUN_SCRIPT = Path(__file__).resolve().parent / "run.py"
SEARCH_PATH = [RUN_SCRIPT.parent / "conf"]


def launch(cfg: DictConfig, config_dir: Path, output_dir: Path) -> None:
    """Run ``cfg.runs`` over ``cfg.seeds`` (shared by data noise and initialization) with ``cfg.overrides``."""
    seeds = "seed=" + ",".join(f"{{init:{s},noise:{s}}}" for s in cfg.seeds)
    runs = OmegaConf.to_container(cfg.runs, resolve=True)
    sweep.launch(RUN_SCRIPT, config_dir, SEARCH_PATH, runs, seeds, list(cfg.overrides), output_dir, cfg.n_jobs)
