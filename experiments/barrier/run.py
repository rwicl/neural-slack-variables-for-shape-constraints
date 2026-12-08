"""Train one barrier certificate run."""

import logging
import os
from pathlib import Path

import hydra
import pandas as pd
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from experiments.barrier.model import BarrierModel
from experiments.barrier.problem import BarrierProblem
from nsv.method import build_method
from nsv.nn.fnn import positive_net
from nsv.train import cosine_from, param_groups, train

log = logging.getLogger(__name__)

OmegaConf.register_new_resolver("run_subdir", lambda dirname, seed: f"{dirname}/seed_{seed}" if dirname else f"seed_{seed}")


def build(cfg: DictConfig):
    """Build problem, model and method; draws the model and auxiliary nets from ``seed.init``."""
    problem = BarrierProblem(**cfg.problem, grid_shape=cfg.points.shape, seed_data=cfg.seed.data)
    torch.manual_seed(cfg.seed.init)
    model = BarrierModel(**cfg.model)
    options = OmegaConf.to_container(cfg.method)
    if "slack" in cfg:
        options["slack_net"] = positive_net(in_channels=2, out_channels=3, **cfg.slack)
    return problem, model, build_method(model, problem, **options)


@hydra.main(version_base=None, config_path="conf", config_name="base")
def main(cfg: DictConfig) -> None:
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    if "SWEEP_SKIP_FINISHED" in os.environ and (output_dir / "metrics.csv").exists():
        log.info("Skipping %s: metrics.csv exists", output_dir)
        return
    problem, model, method = build(cfg)
    primal = instantiate(cfg.optimizer, param_groups(model, method), _convert_="all")
    rows = train(
        model,
        method,
        problem,
        [problem.data],
        primal,
        torch.Generator().manual_seed(cfg.seed.points) if cfg.points.randomize else None,
        lr_scheduler=cosine_from(primal, cfg.train.num_epochs, **cfg.scheduler),
        **cfg.train,
    )
    torch.save(model.state_dict(), output_dir / "model.pt")
    if hasattr(method, "slack_net"):
        torch.save(method.slack_net.state_dict(), output_dir / "slack_net.pt")
    pd.DataFrame(rows).to_csv(output_dir / "metrics.csv", index=False)


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    main()
