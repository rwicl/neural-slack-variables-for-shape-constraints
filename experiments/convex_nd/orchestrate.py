"""Launch convex sweeps of :mod:`experiments.convex_nd.run`."""

from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from experiments import sweep

RUN_SCRIPT = Path(__file__).resolve().parent / "run.py"
SEARCH_PATH = [RUN_SCRIPT.parent / "conf"]


def seed_sweep(seeds: list[int]) -> str:
    """Seed index ``i`` uses init ``1 + i``, noise ``40 + i``, data ``i``, target ``123 + i`` and points ``1000 + i``.

    The constraint points need a seed of their own: Sobol draws with equal seeds share their leading points,
    so ``points = data`` would put the observations into the fixed constraint grid.
    """
    return "seed=" + ",".join(f"{{init:{1 + i},noise:{40 + i},data:{i},target:{123 + i},points:{1000 + i}}}" for i in seeds)


def launch(cfg: DictConfig, config_dir: Path, output_dir: Path) -> None:
    """Run ``cfg.runs``, in order, over the seed indices ``cfg.seeds`` with ``cfg.overrides``."""
    runs = OmegaConf.to_container(cfg.runs, resolve=True)
    sweep.launch(RUN_SCRIPT, config_dir, SEARCH_PATH, runs, seed_sweep(cfg.seeds), list(cfg.overrides), output_dir, cfg.n_jobs)
