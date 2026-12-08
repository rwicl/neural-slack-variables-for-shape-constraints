"""Train one convex regression run and estimate its violations by Monte Carlo."""

import logging
import os
from pathlib import Path

import hydra
import pandas as pd
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from experiments.convex_nd.model import ICNN, ConvexModel
from experiments.convex_nd.problem import ConvexProblem, estimate_violations, target
from nsv.method import build_method
from nsv.nn.fnn import positive_net
from nsv.train import cosine_from, param_groups, train

log = logging.getLogger(__name__)


def build(cfg: DictConfig):
    """Build problem, model and method; draws data, then model and auxiliary nets from ``seed.init``."""
    p = cfg.problem
    problem = ConvexProblem(
        target(p.num_pieces, p.dim, p.mu, p.eps, cfg.seed.target),
        p.num_data_points,
        p.noise_std,
        cfg.seed.data,
        cfg.seed.noise,
        cfg.points.size,
        p.pad,
        cfg.seed.points,
        cfg.device,
    )
    torch.manual_seed(cfg.seed.init)
    model_cfg = OmegaConf.to_container(cfg.model)
    model = ICNN(p.dim, model_cfg["hidden_channels"]) if model_cfg["type"] == "icnn" else ConvexModel(p.dim, **model_cfg)
    options = OmegaConf.to_container(cfg.method)
    if "slack" in cfg:
        options["slack_net"] = positive_net(in_channels=p.dim, out_channels=1, **cfg.slack)
    model.to(cfg.device)
    if "slack_net" in options:
        options["slack_net"].to(cfg.device)
    return problem, model, build_method(model, problem, **options)


@hydra.main(version_base=None, config_path="conf", config_name="base")
def main(cfg: DictConfig) -> None:
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    if "SWEEP_SKIP_FINISHED" in os.environ and (output_dir / "metrics.csv").exists():
        log.info("Skipping %s: metrics.csv exists", output_dir)
        return
    log.info("Training %s, d = %s, seed %s, on %s: %s", HydraConfig.get().job.config_name, cfg.problem.dim, cfg.seed.init, cfg.device, output_dir)
    problem, model, method = build(cfg)
    primal = instantiate(cfg.optimizer, param_groups(model, method), _convert_="all")
    rows = train(
        model,
        method,
        problem,
        [problem.data],
        primal,
        torch.Generator().manual_seed(cfg.seed.points) if cfg.points.randomize else None,
        lr_scheduler=cosine_from(primal, cfg.train.num_epochs, **cfg.scheduler) if "scheduler" in cfg else None,
        **cfg.train,
    )
    model.requires_grad_(False)
    violations = estimate_violations(problem, model, **cfg.estimate_violations)
    log.info("Violations: %s", violations)
    pd.DataFrame([violations]).to_csv(output_dir / "violations.csv", index=False)
    torch.save(model.state_dict(), output_dir / "model.pt")
    if hasattr(method, "slack_net"):
        torch.save(method.slack_net.state_dict(), output_dir / "slack_net.pt")
    pd.DataFrame(rows).to_csv(output_dir / "metrics.csv", index=False)


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    main()
