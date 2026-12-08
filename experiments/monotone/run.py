"""Train one monotone regression run."""

import logging
import os
from pathlib import Path

import hydra
import pandas as pd
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from experiments.monotone.model import CMNN, MonotoneModel
from experiments.monotone.problem import MonotoneProblem
from experiments.monotone.trajectory import Trajectory
from nsv.method import build_method
from nsv.nn.fnn import positive_net
from nsv.train import cosine_from, param_groups, train

log = logging.getLogger(__name__)

OmegaConf.register_new_resolver("run_subdir", lambda dirname, seed: f"{dirname}/seed_{seed}" if dirname else f"seed_{seed}")


def build(cfg: DictConfig):
    """Build problem, model and method; draws data, then model and auxiliary nets from ``seed.init``."""
    problem = MonotoneProblem(**cfg.problem, num_points=cfg.points.size, seed_noise=cfg.seed.noise, device=cfg.device)
    torch.manual_seed(cfg.seed.init)
    model_cfg = OmegaConf.to_container(cfg.model)
    model = (CMNN(model_cfg["hidden_channels"], model_cfg["hidden_activation"]) if model_cfg["type"] == "cmnn" else MonotoneModel(**model_cfg))
    options = OmegaConf.to_container(cfg.method, resolve=True)
    if "slack" in cfg:
        options["slack_net"] = positive_net(in_channels=1, out_channels=1, **cfg.slack)
    model.to(cfg.device)
    if "slack_net" in options:
        options["slack_net"].to(cfg.device)
    method = build_method(model, problem, **options)
    return problem, model, method


def fit(cfg: DictConfig, problem, model, method, callbacks: list = ()) -> pd.DataFrame:
    primal = instantiate(cfg.optimizer, param_groups(model, method), _convert_="all")
    generator = torch.Generator(device=cfg.device).manual_seed(cfg.seed.init) if cfg.points.randomize else None
    rows = train(
        model,
        method,
        problem,
        [problem.data],
        primal,
        generator,
        lr_scheduler=cosine_from(primal, cfg.train.num_epochs, **cfg.scheduler) if "scheduler" in cfg else None,
        callbacks=callbacks,
        **cfg.train,
    )
    return pd.DataFrame(rows)


@hydra.main(version_base=None, config_path="conf", config_name="base")
def main(cfg: DictConfig) -> None:
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    if "SWEEP_SKIP_FINISHED" in os.environ and (output_dir / "metrics.csv").exists():
        log.info("Skipping %s: metrics.csv exists", output_dir)
        return
    problem, model, method = build(cfg)
    trajectory = None if cfg.trajectory_points is None else Trajectory(problem, cfg.trajectory_points, cfg.train.num_epochs)
    metrics = fit(cfg, problem, model, method, [] if trajectory is None else [trajectory])
    if trajectory is not None:
        trajectory.save(output_dir)
    torch.save(model.state_dict(), output_dir / "model.pt")
    if hasattr(method, "slack_net"):
        torch.save(method.slack_net.state_dict(), output_dir / "slack_net.pt")
    for key in ("lam", "target"):
        if hasattr(method, key):
            torch.save({k: v.detach().cpu() for k, v in getattr(method, key).items()}, output_dir / f"{key}.pt")
    metrics.to_csv(output_dir / "metrics.csv", index=False)


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    main()
